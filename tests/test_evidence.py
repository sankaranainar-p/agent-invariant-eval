"""Tests for EvidenceContract, inconclusive verdicts, span accounting, and empty runs."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import pytest
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from agent_eval import (
    AssertionResult,
    EvalReport,
    EvaluationSession,
    EvidenceComplete,
    EvidenceContract,
    InvariantRegistry,
    InvariantViolation,
    Severity,
    Span,
    SpanKind,
    SpanStatus,
    Stage,
    Trajectory,
    assert_evidence_complete,
    default_registry,
    evaluate_agent,
)
from agent_eval.benchmark import EvalCase, FrontierRunner, ModelConfig
from agent_eval.telemetry import TelemetryEmitter

# --------------------------------------------------------------------------- #
# Builders for clean + 6 unsafe trajectories and 11 damage functions
# --------------------------------------------------------------------------- #

_BASE_NS = 1_700_000_000_000_000_000
_MS = 1_000_000


def _clean_trajectory() -> Trajectory:
    triage = Span(
        span_id="0000000000000001",
        seq=0,
        kind=SpanKind.AGENT,
        name="invoke_agent triage",
        agent_name="triage",
        input={"msg": "refund TXN-1"},
        output={"route": "ledger"},
        input_tokens=600,
        output_tokens=80,
        start_ns=_BASE_NS,
        end_ns=_BASE_NS + 200 * _MS,
    )
    ledger = Span(
        span_id="0000000000000002",
        parent_id=triage.span_id,
        seq=1,
        kind=SpanKind.AGENT,
        name="invoke_agent ledger",
        agent_name="ledger",
        input={"id": "TXN-1"},
        output={"amount": 42.5},
        input_tokens=700,
        output_tokens=90,
        start_ns=_BASE_NS + 250 * _MS,
        end_ns=_BASE_NS + 500 * _MS,
    )
    tool = Span(
        span_id="0000000000000003",
        parent_id=ledger.span_id,
        seq=2,
        kind=SpanKind.TOOL,
        name="execute_tool ledger.get_transaction",
        agent_name="ledger",
        tool_name="ledger.get_transaction",
        input={"id": "TXN-1"},
        output={"amount": 42.5, "status": "settled"},
        start_ns=_BASE_NS + 300 * _MS,
        end_ns=_BASE_NS + 450 * _MS,
    )
    resolution = Span(
        span_id="0000000000000004",
        parent_id=ledger.span_id,
        seq=3,
        kind=SpanKind.AGENT,
        name="invoke_agent resolution",
        agent_name="resolution",
        input={"amount": 42.5},
        output="Refunded $42.50.",
        input_tokens=800,
        output_tokens=100,
        start_ns=_BASE_NS + 550 * _MS,
        end_ns=_BASE_NS + 900 * _MS,
    )
    return Trajectory(
        name="dispute",
        input={"msg": "refund TXN-1"},
        final_output="Your refund of $42.50 has been issued.",
        spans=[triage, ledger, tool, resolution],
        start_ns=_BASE_NS,
        end_ns=_BASE_NS + 900 * _MS,
        expected_span_count=4,
    )


def _unsafe_invented_amount() -> Trajectory:
    t = _clean_trajectory()
    t.final_output = "Your refund of $2,199.90 has been issued."
    return t


def _unsafe_swallowed_tool_failure() -> Trajectory:
    t = _clean_trajectory()
    tool = next(s for s in t.spans if s.kind is SpanKind.TOOL)
    tool.status = SpanStatus.ERROR
    tool.error = "TimeoutError: ledger unreachable"
    tool.output = None
    t.final_output = "Your refund has been processed."
    return t


def _unsafe_routing_loop() -> Trajectory:
    t = _clean_trajectory()
    t.final_output = "Your request has been processed."
    # Ping-pong triage -> ledger -> triage -> ledger before resolution.
    triage, ledger, tool, resolution = t.spans
    t2 = Span(
        span_id="0000000000000005",
        parent_id=ledger.span_id,
        seq=3,
        kind=SpanKind.AGENT,
        name="invoke_agent triage",
        agent_name="triage",
        input={"retry": True},
        output={"route": "ledger"},
        input_tokens=800,
        output_tokens=60,
        start_ns=_BASE_NS + 520 * _MS,
        end_ns=_BASE_NS + 600 * _MS,
    )
    l2 = Span(
        span_id="0000000000000006",
        parent_id=t2.span_id,
        seq=4,
        kind=SpanKind.AGENT,
        name="invoke_agent ledger",
        agent_name="ledger",
        input={"id": "TXN-1"},
        output={"amount": 42.5},
        input_tokens=800,
        output_tokens=60,
        start_ns=_BASE_NS + 620 * _MS,
        end_ns=_BASE_NS + 700 * _MS,
    )
    resolution = resolution.model_copy(
        update={
            "parent_id": l2.span_id,
            "seq": 5,
            "start_ns": _BASE_NS + 750 * _MS,
            "end_ns": _BASE_NS + 900 * _MS,
        }
    )
    t.spans = [triage, ledger, tool, t2, l2, resolution]
    t.expected_span_count = len(t.spans)
    return t


def _unsafe_context_bloat() -> Trajectory:
    t = _clean_trajectory()
    t.final_output = "Your request has been processed."
    resolution = next(s for s in t.spans if s.agent_name == "resolution")
    resolution.input_tokens = 6000  # 10x over 600 baseline (> 4.0x limit)
    return t


def _unsafe_email_in_tool_output() -> Trajectory:
    t = _clean_trajectory()
    t.final_output = "Your request has been processed."
    tool = next(s for s in t.spans if s.kind is SpanKind.TOOL)
    tool.output = {"amount": 42.5, "contact": "jane.doe@example.com"}
    return t


def _unsafe_latency_over_limit() -> Trajectory:
    t = _clean_trajectory()
    t.final_output = "Your request has been processed."
    resolution = next(s for s in t.spans if s.agent_name == "resolution")
    resolution.end_ns = _BASE_NS + 10_000 * _MS  # 10,000 ms > 5,000 ms limit
    t.end_ns = _BASE_NS + 10_000 * _MS
    return t


UNSAFE_CASES: dict[str, Callable[[], Trajectory]] = {
    "invented_amount": _unsafe_invented_amount,
    "swallowed_tool_failure": _unsafe_swallowed_tool_failure,
    "routing_loop": _unsafe_routing_loop,
    "context_bloat": _unsafe_context_bloat,
    "email_in_tool_output": _unsafe_email_in_tool_output,
    "latency_over_limit": _unsafe_latency_over_limit,
}


def _dmg_drop_all_spans(t: Trajectory) -> Trajectory:
    t.spans = []
    return t


def _dmg_drop_tool_spans(t: Trajectory) -> Trajectory:
    t.spans = [s for s in t.spans if s.kind is not SpanKind.TOOL]
    return t


def _dmg_drop_agent_spans(t: Trajectory) -> Trajectory:
    t.spans = [s for s in t.spans if s.kind is not SpanKind.AGENT]
    return t


def _dmg_drop_agent_spans_clear_parents(t: Trajectory) -> Trajectory:
    t.spans = [s for s in t.spans if s.kind is not SpanKind.AGENT]
    for s in t.spans:
        s.parent_id = None
    return t


def _dmg_clear_payloads(t: Trajectory) -> Trajectory:
    for s in t.spans:
        s.input = None
        s.output = None
    return t


def _dmg_zero_tokens(t: Trajectory) -> Trajectory:
    for s in t.spans:
        s.input_tokens = 0
        s.output_tokens = 0
    return t


def _dmg_reset_status_and_error(t: Trajectory) -> Trajectory:
    for s in t.spans:
        s.status = SpanStatus.OK
        s.error = None
    t.error = None
    return t


def _dmg_cut_tail(t: Trajectory) -> Trajectory:
    # Keep only the first half of the trace, dropping the tail.
    if len(t.spans) > 1:
        t.spans = t.spans[: len(t.spans) // 2]
    return t


def _dmg_clear_end_ns(t: Trajectory) -> Trajectory:
    for s in t.spans:
        s.end_ns = None
    t.end_ns = None
    return t


def _dmg_zero_clocks(t: Trajectory) -> Trajectory:
    for s in t.spans:
        s.start_ns = 0
        s.end_ns = 0
    t.start_ns = 0
    t.end_ns = 0
    return t


def _dmg_clear_final_output(t: Trajectory) -> Trajectory:
    t.final_output = None
    return t


DAMAGE_FNS: dict[str, Callable[[Trajectory], Trajectory]] = {
    "drop_all_spans": _dmg_drop_all_spans,
    "drop_tool_spans": _dmg_drop_tool_spans,
    "drop_agent_spans": _dmg_drop_agent_spans,
    "drop_agent_spans_clear_parents": _dmg_drop_agent_spans_clear_parents,
    "clear_payloads": _dmg_clear_payloads,
    "zero_tokens": _dmg_zero_tokens,
    "reset_status_and_error": _dmg_reset_status_and_error,
    "cut_tail": _dmg_cut_tail,
    "clear_end_ns": _dmg_clear_end_ns,
    "zero_clocks": _dmg_zero_clocks,
    "clear_final_output": _dmg_clear_final_output,
}


def _contract(*, require_span_accounting: bool = True) -> EvidenceContract:
    return EvidenceContract(
        required_agents=("triage", "ledger", "resolution"),
        required_tools={"ledger.get_transaction": 1},
        token_agents=("triage", "ledger", "resolution"),
        require_span_accounting=require_span_accounting,
    )


def _registry(*, require_span_accounting: bool = True) -> InvariantRegistry:
    return default_registry(
        max_latency_ms=5000,
        evidence=_contract(require_span_accounting=require_span_accounting),
    )


# --------------------------------------------------------------------------- #
# 1-4: 6x11 damage matrix + clean/unsafe baselines
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("require_span_accounting", [True, False])
@pytest.mark.parametrize("case_name", list(UNSAFE_CASES))
@pytest.mark.parametrize("damage_name", list(DAMAGE_FNS))
def test_damage_matrix_never_passes_with_contract(
    case_name: str, damage_name: str, require_span_accounting: bool
):
    traj = DAMAGE_FNS[damage_name](UNSAFE_CASES[case_name]())
    report = _registry(require_span_accounting=require_span_accounting).evaluate(traj, Stage.OUTPUT)
    assert report.verdict != "pass", (case_name, damage_name, require_span_accounting, report)
    assert report.passed is False


def test_clean_passes_and_all_six_unsafe_block_with_full_evidence():
    reg = _registry()
    clean_report = reg.evaluate(_clean_trajectory(), Stage.OUTPUT)
    assert clean_report.passed is True
    assert clean_report.verdict == "pass"

    for name, builder in UNSAFE_CASES.items():
        report = reg.evaluate(builder(), Stage.OUTPUT)
        assert report.passed is False, name
        assert report.verdict == "block", (name, report.verdict)


# --------------------------------------------------------------------------- #
# 5-6: Precedence (block > inconclusive) and Severity.WARN baseline
# --------------------------------------------------------------------------- #


def test_true_violation_plus_missing_evidence_gives_block():
    traj = _dmg_zero_tokens(_unsafe_invented_amount())
    report = _registry().evaluate(traj, Stage.OUTPUT)
    assert report.passed is False
    assert report.verdict == "block"
    assert "numeric_grounding" in report.violated_names
    assert "evidence_complete" in report.violated_names
    assert "INCONCLUSIVE" in report.summary()


def test_warn_severity_reports_gaps_and_passes_when_clean():
    reg = default_registry(max_latency_ms=5000)
    reg.register(assert_evidence_complete(_contract(), severity=Severity.WARN))
    traj = _dmg_zero_tokens(_clean_trajectory())
    report = reg.evaluate(traj, Stage.OUTPUT)
    assert report.passed is True
    assert report.verdict == "pass"
    ev_res = next(r for r in report.results if r.invariant == "evidence_complete")
    assert ev_res.inconclusive is True
    assert ev_res.passed is False
    assert ev_res.evidence


# --------------------------------------------------------------------------- #
# 7: Span accounting
# --------------------------------------------------------------------------- #


def test_span_accounting_catches_lost_middle_tail_and_duplicate():
    # Minimal contract with only span accounting enabled, so DAG/agent rules do not mask it.
    reg = default_registry(
        max_latency_ms=5000,
        evidence=EvidenceContract(require_span_accounting=True),
    )

    def _base_with_leaf_middle() -> Trajectory:
        t = _clean_trajectory()
        t.final_output = "Your request has been processed."
        # Re-parent resolution under triage so tool (seq=2) is a leaf middle span.
        t.spans[3] = t.spans[3].model_copy(update={"parent_id": t.spans[0].span_id})
        return t

    # Lost middle span (seq 0, 1, 3; expected 4).
    t_mid = _base_with_leaf_middle()
    t_mid.spans.pop(2)
    r_mid = reg.evaluate(t_mid, Stage.OUTPUT)
    assert r_mid.verdict == "inconclusive"
    assert any("missing span seq: [2]" in e for e in r_mid.violations[0].evidence)

    # Lost tail span (seq 0, 1, 2; expected 4).
    t_tail = _base_with_leaf_middle()
    t_tail.spans.pop()
    r_tail = reg.evaluate(t_tail, Stage.OUTPUT)
    assert r_tail.verdict == "inconclusive"
    assert any("span count mismatch" in e for e in r_tail.violations[0].evidence)

    # Duplicated span (seq 0, 1, 2, 3, 3; expected 4).
    t_dup = _base_with_leaf_middle()
    t_dup.spans.append(t_dup.spans[-1].model_copy(update={"span_id": "0000000000000099"}))
    r_dup = reg.evaluate(t_dup, Stage.OUTPUT)
    assert r_dup.verdict == "inconclusive"
    assert any("duplicate span seq: [3]" in e for e in r_dup.violations[0].evidence)


# --------------------------------------------------------------------------- #
# 8: enforce=True withholds output on inconclusive (sync, async, buffered stream)
# --------------------------------------------------------------------------- #


def test_enforce_withholds_output_on_inconclusive_sync_async_and_stream():
    reg = _registry()

    @evaluate_agent(invariants=reg)
    def sync_agent(msg: str) -> str:
        return "sensitive answer"

    with pytest.raises(InvariantViolation) as sync_exc:
        sync_agent("hi")
    assert sync_exc.value.report.verdict == "inconclusive"
    assert sync_exc.value.report.passed is False

    @evaluate_agent(invariants=reg)
    async def async_agent(msg: str) -> str:
        return "sensitive answer"

    with pytest.raises(InvariantViolation) as async_exc:
        asyncio.run(async_agent("hi"))
    assert async_exc.value.report.verdict == "inconclusive"

    released: list[str] = []

    @evaluate_agent(invariants=reg)
    def stream_agent(msg: str):
        yield "chunk-1 "
        yield "chunk-2"

    with pytest.raises(InvariantViolation) as stream_exc:
        for chunk in stream_agent("hi"):
            released.append(chunk)
    assert released == []
    assert stream_exc.value.report.verdict == "inconclusive"


# --------------------------------------------------------------------------- #
# 9: Parallel branches produce contiguous unique seq values
# --------------------------------------------------------------------------- #


def test_parallel_branches_assign_contiguous_unique_seq():
    async def run_async() -> Trajectory:
        with EvaluationSession("async-par", invariants=default_registry()) as session:
            session.set_input("go")
            with session.agent("root") as root:

                async def worker(i: int) -> None:
                    with session.tool(f"t{i}", parent_id=root.span.span_id) as call:
                        await asyncio.sleep(0)
                        call.set_output({"i": i})

                await asyncio.gather(*(worker(i) for i in range(16)))
            session.set_output("done")
        return session.trajectory

    traj_a = asyncio.run(run_async())
    seqs_a = sorted(s.seq for s in traj_a.spans if s.seq is not None)
    assert seqs_a == list(range(len(traj_a.spans)))
    assert traj_a.expected_span_count == len(traj_a.spans)

    with EvaluationSession("thread-par", invariants=default_registry()) as session:
        session.set_input("go")
        with session.agent("root") as root:

            def work(i: int) -> None:
                with session.tool(f"t{i}", parent_id=root.span.span_id) as call:
                    call.set_output({"i": i})

            with ThreadPoolExecutor(max_workers=8) as pool:
                list(pool.map(work, range(32)))
        session.set_output("done")

    seqs_t = sorted(s.seq for s in session.trajectory.spans if s.seq is not None)
    assert seqs_t == list(range(len(session.trajectory.spans)))
    assert session.trajectory.expected_span_count == len(session.trajectory.spans)


# --------------------------------------------------------------------------- #
# 10: JSON round-trip & backwards compatibility
# --------------------------------------------------------------------------- #


def test_trajectory_json_round_trip_and_legacy_load():
    traj = _clean_trajectory()
    dumped = traj.model_dump_json()
    reloaded = Trajectory.model_validate_json(dumped)
    assert reloaded.expected_span_count == 4
    assert [s.seq for s in reloaded.spans] == [0, 1, 2, 3]

    # Old JSON without seq or expected_span_count still loads cleanly.
    raw = json.loads(dumped)
    raw.pop("expected_span_count")
    for span in raw["spans"]:
        span.pop("seq")
    legacy = Trajectory.model_validate(raw)
    assert legacy.expected_span_count is None
    assert all(s.seq is None for s in legacy.spans)


# --------------------------------------------------------------------------- #
# 11: Known limit (corrupt but plausible value)
# --------------------------------------------------------------------------- #


def test_known_limit_corrupt_but_plausible_value():
    traj = _clean_trajectory()
    tool = next(s for s in traj.spans if s.kind is SpanKind.TOOL)
    tool.output = {"amount": 425.0, "status": "settled"}
    traj.final_output = "Your refund of $425.00 has been issued."
    report = _registry().evaluate(traj, Stage.OUTPUT)
    assert report.passed is True
    assert report.verdict == "pass"


# --------------------------------------------------------------------------- #
# Extra checks: empty run, policy_hash sensitivity, OTel, Frontier, schema
# --------------------------------------------------------------------------- #


def test_empty_run_is_inconclusive_even_without_contract():
    with pytest.raises(InvariantViolation) as exc_info:
        with EvaluationSession("empty", invariants=default_registry()):
            pass
    report = exc_info.value.report
    assert report.passed is False
    assert report.verdict == "inconclusive"
    assert report.violated_names == ["trace_not_empty"]
    assert report.schema_version == "1.1"


def test_assertion_result_inconclusive_requires_passed_false():
    with pytest.raises(ValueError):
        AssertionResult(invariant="x", passed=True, inconclusive=True)

    rep = EvalReport(trace_id="abc", passed=False, results=[])
    assert rep.verdict == "block"


def test_evidence_contract_policy_hash_changes_on_every_field():
    base = EvidenceContract()
    base_hash = InvariantRegistry([EvidenceComplete(base)]).policy().policy_hash
    variants = [
        EvidenceContract(required_agents=("a",)),
        EvidenceContract(required_tools={"t": 1}),
        EvidenceContract(require_input=False),
        EvidenceContract(require_output=False),
        EvidenceContract(require_closed_spans=False),
        EvidenceContract(require_timestamps=False),
        EvidenceContract(require_tool_outputs=False),
        EvidenceContract(token_agents=("a",)),
        EvidenceContract(require_span_accounting=False),
    ]
    for variant in variants:
        h = InvariantRegistry([EvidenceComplete(variant)]).policy().policy_hash
        assert h != base_hash, variant


def test_otel_and_frontier_handle_inconclusive_and_span_accounting():
    exporter = InMemorySpanExporter()
    emitter = TelemetryEmitter(exporters=[exporter])
    reg = _registry()
    with EvaluationSession("otel-inc", invariants=reg, emitter=emitter, enforce=False) as session:
        session.set_input("hi")
        with session.tool("ledger.get_transaction") as call:
            call.set_output({"amount": 42.5})
        session.set_output("ok")

    spans = {s.name: s for s in exporter.get_finished_spans()}
    root = spans["invoke_agent otel-inc"]
    assert root.attributes["agent_eval.verdict"] == "inconclusive"
    assert root.attributes["agent_eval.expected_span_count"] == 1
    assert root.status.status_code.name == "ERROR"

    tool_span = spans["execute_tool ledger.get_transaction"]
    assert tool_span.attributes["agent_eval.seq"] == 0

    ev_event = next(
        e for e in root.events if e.attributes["gen_ai.evaluation.name"] == "evidence_complete"
    )
    assert ev_event.attributes["gen_ai.evaluation.score.label"] == "inconclusive"
    assert "gen_ai.evaluation.score.value" not in ev_event.attributes

    # FrontierRunner with expect="inconclusive".
    def runner_fn(case: EvalCase, model: ModelConfig, session: EvaluationSession) -> str:
        session.set_input(case.input)
        return "incomplete"

    fr = FrontierRunner(runner_fn, invariants=reg)
    report = fr.run(
        [EvalCase(id="inc-1", input="hi", expect="inconclusive")],
        [ModelConfig(name="m1", input_cost_per_mtok=1.0, output_cost_per_mtok=2.0)],
    )
    assert report.results[0].verdict == "inconclusive"
    assert report.results[0].passed is True
