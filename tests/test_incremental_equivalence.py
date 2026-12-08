"""Verify incremental Trajectory indexing produces byte-identical reports."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any
from unittest.mock import patch

import mock_agent
import pytest

from agent_eval import (
    EvaluationSession,
    InvariantRegistry,
    InvariantViolation,
    SimClock,
    Span,
    SpanKind,
    SpanStatus,
    Stage,
    Trajectory,
    default_registry,
)
from agent_eval.benchmark import load_dataset
from agent_eval.schemas import EvalReport

DATASET_PATH = (
    Path(__file__).resolve().parent.parent
    / "examples"
    / "payment_dispute_agent"
    / "test_suite.jsonl"
)


def _normalize_report_json(report: EvalReport, span_order: list[str] | None = None) -> str:
    """Serialize report with random trace_id and span_ids mapped to span indices."""
    id_map = {sid: f"span-{idx}" for idx, sid in enumerate(span_order or [])}
    norm_results = [
        r.model_copy(update={"span_ids": [id_map.get(sid, sid) for sid in r.span_ids]})
        for r in report.results
    ]
    return report.model_copy(
        update={"trace_id": "0" * 32, "results": norm_results}
    ).model_dump_json()


def _run_case(case: Any, model: Any, *, incremental: bool) -> tuple[bool, str]:
    clock = SimClock(start_ns=1_000_000_000)
    registry = mock_agent.build_registry()
    session = EvaluationSession(
        "payment_dispute",
        invariants=registry,
        clock=clock,
        model=model.name,
    )
    if not incremental:
        session.trajectory._index = None
    try:
        with session:
            session.set_input(case.input)
            output = mock_agent.run_dispute(case, model, session)
            session.set_output(output)
    except InvariantViolation as exc:
        span_order = [s.span_id for s in session.trajectory.spans]
        return False, _normalize_report_json(exc.report, span_order)
    assert session.report is not None
    span_order = [s.span_id for s in session.trajectory.spans]
    return True, _normalize_report_json(session.report, span_order)


def _all_fixture_pairs() -> list[tuple[Any, Any]]:
    cases = load_dataset(DATASET_PATH)
    return [(case, model) for case in cases for model in mock_agent.MODELS]


@pytest.mark.parametrize(
    ("case", "model"),
    _all_fixture_pairs(),
    ids=lambda x: getattr(x, "id", getattr(x, "name", str(x))),
)
def test_payment_dispute_fixtures_byte_identical(case: Any, model: Any) -> None:
    inc_ok, inc_json = _run_case(case, model, incremental=True)
    full_ok, full_json = _run_case(case, model, incremental=False)
    assert inc_ok == full_ok
    assert inc_json == full_json


@pytest.mark.parametrize("violation_kind", ["span_pii", "output_grounding"])
def test_2000_span_run_with_planted_violation_byte_identical(violation_kind: str) -> None:
    def _run(*, incremental: bool) -> tuple[bool, str]:
        clock = SimClock(start_ns=1_000_000_000)
        registry = default_registry(max_latency_ms=600_000, max_tokens=500_000)
        session = EvaluationSession("scale_2000", invariants=registry, clock=clock)
        if not incremental:
            session.trajectory._index = None
        try:
            with session:
                session.set_input({"message": "Batch audit"})
                with session.agent("worker") as agent_scope:
                    agent_scope.set_tokens(input_tokens=600, output_tokens=100)
                    for i in range(2_000):
                        clock.advance(1.0)
                        payload: dict[str, Any] = {"idx": i}
                        if violation_kind == "span_pii" and i == 1_500:
                            payload["ssn"] = "123-45-6789"
                        with session.tool("ledger.check", input=payload) as call:
                            call.set_output({"amount": 42.50})
                if violation_kind == "output_grounding":
                    session.set_output("Total refund is $999.99.")
                else:
                    session.set_output("Total refund is $42.50.")
        except InvariantViolation as exc:
            # Normalize span_ids (UUIDs) while comparing every other byte verbatim.
            norm_results = [
                r.model_copy(update={"span_ids": [f"span-{k}" for k in range(len(r.span_ids))]})
                for r in exc.report.results
            ]
            norm = exc.report.model_copy(update={"results": norm_results})
            return False, _normalize_report_json(norm)
        assert session.report is not None
        return True, _normalize_report_json(session.report)

    inc_ok, inc_json = _run(incremental=True)
    full_ok, full_json = _run(incremental=False)
    assert inc_ok is False
    assert inc_ok == full_ok
    assert inc_json == full_json


def test_rollup_and_dag_edge_cases_byte_identical() -> None:
    def _run_rollup(*, incremental: bool) -> str:
        clock = SimClock(start_ns=1_000_000_000)
        registry = default_registry(max_latency_ms=60_000, max_tokens=50_000)
        session = EvaluationSession("rollup", invariants=registry, clock=clock)
        if not incremental:
            session.trajectory._index = None
        with session:
            with session.agent("supervisor") as parent:
                with session.llm("small") as child:
                    child.set_tokens(input_tokens=300, output_tokens=50)
                # Exact roll-up on parent after child closed.
                parent.set_tokens(input_tokens=300, output_tokens=50)
            session.set_output("Done.")
        assert session.report is not None
        return _normalize_report_json(session.report)

    assert _run_rollup(incremental=True) == _run_rollup(incremental=False)

    def _run_unknown_parent(*, incremental: bool) -> str:
        clock = SimClock(start_ns=1_000_000_000)
        registry = default_registry()
        session = EvaluationSession("bad_dag", invariants=registry, clock=clock)
        if not incremental:
            session.trajectory._index = None
        try:
            with session:
                session.record_span(
                    Span(
                        span_id="aaaaaaaaaaaaaaaa",
                        parent_id="bbbbbbbbbbbbbbbb",
                        kind=SpanKind.TOOL,
                        name="execute_tool orphan",
                        tool_name="orphan",
                        start_ns=1_000_000_000,
                        end_ns=1_001_000_000,
                    )
                )
        except InvariantViolation as exc:
            return _normalize_report_json(exc.report)
        raise AssertionError("expected DAG violation")

    assert _run_unknown_parent(incremental=True) == _run_unknown_parent(incremental=False)


@pytest.mark.parametrize(
    "mode",
    [
        "exact_rollup",
        "partial_rollup",
        "over_rollup_input_smaller",
        "over_rollup_output_smaller",
        "reset_tokens_up_down_zero",
        "multilevel_rollup",
        "zero_ms_tie_partial_rollup",
    ],
)
def test_rollup_token_patterns_byte_identical_and_incremental(mode: str) -> None:
    """Every roll-up and re-set token pattern stays incremental and byte-identical."""

    def _run(*, incremental: bool) -> str:
        clock = SimClock(start_ns=1_000_000_000)
        registry = default_registry(max_latency_ms=600_000, max_tokens=500_000)
        session = EvaluationSession(f"tok_{mode}", invariants=registry, clock=clock)
        if not incremental:
            session.trajectory._index = None
        with session:
            if mode == "exact_rollup":
                for i in range(15):
                    clock.advance(1.0)
                    with session.agent("worker") as ag:
                        with session.llm("model-a") as llm:
                            llm.set_tokens(input_tokens=500, output_tokens=50)
                        with session.tool("ledger.get", input={"i": i}) as call:
                            call.set_output({"amount": 42.50})
                        ag.set_tokens(input_tokens=500, output_tokens=50)
            elif mode == "partial_rollup":
                with session.agent("worker") as ag:
                    clock.advance(1.0)
                    with session.llm("model-a") as llm:
                        llm.set_tokens(input_tokens=400, output_tokens=40)
                    ag.set_tokens(input_tokens=650, output_tokens=90)
                clock.advance(1.0)
                with session.agent("worker") as ag2:
                    clock.advance(1.0)
                    with session.llm("model-a") as llm2:
                        llm2.set_tokens(input_tokens=800, output_tokens=60)
                    ag2.set_tokens(input_tokens=900, output_tokens=80)
            elif mode == "over_rollup_input_smaller":
                with session.agent("worker") as ag:
                    clock.advance(1.0)
                    with session.llm("model-a") as llm:
                        llm.set_tokens(input_tokens=500, output_tokens=50)
                    # Parent input < child input => cannot be a roll-up; both counted in full.
                    ag.set_tokens(input_tokens=400, output_tokens=100)
            elif mode == "over_rollup_output_smaller":
                with session.agent("worker") as ag:
                    clock.advance(1.0)
                    with session.llm("model-a") as llm:
                        llm.set_tokens(input_tokens=500, output_tokens=100)
                    # Parent output < child output => cannot be a roll-up; both counted in full.
                    ag.set_tokens(input_tokens=700, output_tokens=40)
            elif mode == "reset_tokens_up_down_zero":
                with session.agent("worker") as ag:
                    ag.set_tokens(input_tokens=600, output_tokens=50)
                    with session.llm("model-a") as llm:
                        llm.set_tokens(input_tokens=500, output_tokens=40)
                        llm.set_tokens(input_tokens=800, output_tokens=80)
                        llm.set_tokens(input_tokens=300, output_tokens=20)
                    ag.set_tokens(input_tokens=900, output_tokens=100)
                    ag.set_tokens(input_tokens=300, output_tokens=20)
                    ag.set_tokens(input_tokens=0, output_tokens=0)
            elif mode == "multilevel_rollup":
                with session.agent("root") as root:
                    clock.advance(1.0)
                    with session.agent("child") as child:
                        clock.advance(1.0)
                        with session.llm("model-a") as llm:
                            llm.set_tokens(input_tokens=450, output_tokens=45)
                        child.set_tokens(input_tokens=500, output_tokens=55)
                    root.set_tokens(input_tokens=500, output_tokens=55)
            elif mode == "zero_ms_tie_partial_rollup":
                # Do NOT advance clock: parent and child share the exact same start_ns.
                with session.agent("worker") as ag:
                    with session.llm("model-a") as llm:
                        llm.set_tokens(input_tokens=600, output_tokens=40)
                    ag.set_tokens(input_tokens=900, output_tokens=70)
            session.set_output("Confirmed.")
        if incremental:
            idx = session.trajectory._index
            assert idx is not None
            assert idx.valid
            assert not idx.tokens_dirty
        assert session.report is not None
        span_order = [s.span_id for s in session.trajectory.spans]
        return _normalize_report_json(session.report, span_order)

    assert _run(incremental=True) == _run(incremental=False)


def _run_with_gate_trace(
    workload: Any,
    *,
    incremental: bool,
    registry: InvariantRegistry,
    clock: SimClock,
) -> tuple[bool, Stage | None, list[tuple[Stage, list[tuple[str, bool, str, dict[str, float]]]]]]:
    """Run ``workload(session)`` and capture every gate's results."""
    gate_trace: list[tuple[Stage, list[tuple[str, bool, str, dict[str, float]]]]] = []
    orig_evaluate = registry.evaluate

    def _recording_evaluate(
        trajectory: Trajectory,
        stage: Stage = Stage.OUTPUT,
        *,
        span: Span | None = None,
    ) -> EvalReport:
        report = orig_evaluate(trajectory, stage, span=span)
        gate_trace.append(
            (
                stage,
                [(r.invariant, r.passed, r.message, dict(r.metrics)) for r in report.results],
            )
        )
        return report

    with patch.object(registry, "evaluate", side_effect=_recording_evaluate):
        if incremental:
            session = EvaluationSession("diff", invariants=registry, clock=clock)
        else:
            with patch.object(Trajectory, "_enable_index", lambda self: None):
                session = EvaluationSession("diff", invariants=registry, clock=clock)
        try:
            with session:
                workload(session)
        except InvariantViolation as exc:
            return False, exc.report.blocked_at, gate_trace
        assert session.report is not None
        return session.report.passed, session.report.blocked_at, gate_trace


def test_no_context_bloat_start_ns_tie_break_repro() -> None:
    """Fixed repro: on equal start_ns, earlier recorded span (L1=698) is baseline in both paths."""

    def _workload(session: EvaluationSession, clock: SimClock) -> None:
        clock._now = 1_001_000_000
        with session.agent("A"):
            clock._now = 1_002_000_000
            with session.tool("lookup", input={"id": 1}) as call:
                call.set_output({"ok": True})
            clock._now = 1_103_000_000
            with session.llm("m") as llm1:
                llm1.set_tokens(input_tokens=698, output_tokens=50)
            # Same start_ns=1_103_000_000 for agent B and nested agent C.
            with session.agent("B"):
                with session.agent("C") as ag_c:
                    child_in = 0
                    child_out = 0
                    for ts, tok in [
                        (1_108_000_000, 100),
                        (1_150_000_000, 100),
                        (1_220_000_000, 100),
                        (1_329_000_000, 100),
                    ]:
                        clock._now = ts
                        with session.llm("m") as child_llm:
                            child_llm.set_tokens(input_tokens=tok, output_tokens=10)
                        child_in += tok
                        child_out += 10
                    # Rolled up over children with remainder 2843 (4.07x of 698 > 4.0x).
                    ag_c.set_tokens(input_tokens=child_in + 2843, output_tokens=child_out + 20)
        session.set_output("Done.")

    def _run(incremental: bool) -> tuple[Any, ...]:
        clock = SimClock(start_ns=1_000_000_000)
        registry = default_registry(max_latency_ms=600_000, max_tokens=500_000)
        return _run_with_gate_trace(
            lambda s: _workload(s, clock),
            incremental=incremental,
            registry=registry,
            clock=clock,
        )

    inc_passed, inc_blocked, inc_trace = _run(True)
    full_passed, full_blocked, full_trace = _run(False)
    assert inc_passed is False
    assert inc_blocked is Stage.SPAN
    assert (inc_passed, inc_blocked) == (full_passed, full_blocked)
    assert inc_trace == full_trace


def _execute_random_case(seed: int, session: EvaluationSession, clock: SimClock) -> None:
    rng = random.Random(seed)
    agent_names = ["alpha", "beta", "gamma", "delta"]
    session.set_input({"message": f"case-{seed}"})

    def _maybe_tick() -> None:
        # Frequently return the exact same timestamp to stress start_ns tie-breaking.
        if rng.random() < 0.45:
            clock.advance(float(rng.choice([1, 2, 5, 10])))

    def _emit_subtree(depth: int) -> tuple[int, int]:
        """Emit a random nested subtree and return (child_in_sum, child_out_sum)."""
        _maybe_tick()
        kind = rng.choice(["agent", "llm", "tool"])
        if depth >= 3:
            kind = rng.choice(["llm", "tool"])

        if kind == "tool":
            with session.tool(
                f"tool_{rng.randrange(3)}",
                input={"k": rng.randrange(5)} if rng.random() < 0.5 else None,
            ) as call:
                _maybe_tick()
                call.set_output({"ok": True})
                if rng.random() < 0.1:
                    call.span.status = SpanStatus.ERROR
                    call.mark_handled()
            return 0, 0

        if kind == "llm":
            with session.llm("model-x") as llm:
                in_tok = rng.choice([0, 100, 300, 600, 1200, 2600])
                out_tok = rng.choice([0, 20, 60, 150])
                if rng.random() < 0.85:
                    llm.set_tokens(input_tokens=in_tok, output_tokens=out_tok)
                if rng.random() < 0.2:
                    in_tok = rng.choice([0, 200, 700, 1500])
                    out_tok = rng.choice([0, 30, 90])
                    llm.set_tokens(input_tokens=in_tok, output_tokens=out_tok)
                _maybe_tick()
            return in_tok, out_tok

        # Agent span with optional tokens before children, nested children, and roll-up after.
        name = rng.choice(agent_names)
        with session.agent(name) as ag:
            pre_in = 0
            pre_out = 0
            if rng.random() < 0.35:
                pre_in = rng.choice([0, 200, 600, 900])
                pre_out = rng.choice([0, 25, 80])
                ag.set_tokens(input_tokens=pre_in, output_tokens=pre_out)
            sub_in = 0
            sub_out = 0
            n_children = rng.randint(0, 3)
            for _ in range(n_children):
                c_in, c_out = _emit_subtree(depth + 1)
                sub_in += c_in
                sub_out += c_out
            mode = rng.choice(
                ["none", "exact_rollup", "partial_rollup", "over_rollup_in", "over_rollup_out"]
            )
            if mode == "exact_rollup" and (sub_in or sub_out):
                ag.set_tokens(input_tokens=sub_in, output_tokens=sub_out)
                return sub_in, sub_out
            if mode == "partial_rollup":
                extra_in = rng.choice([100, 500, 2500])
                extra_out = rng.choice([10, 50])
                ag.set_tokens(input_tokens=sub_in + extra_in, output_tokens=sub_out + extra_out)
                return sub_in + extra_in, sub_out + extra_out
            if mode == "over_rollup_in" and sub_in > 0:
                ag_in = max(0, sub_in - rng.randint(1, sub_in))
                ag_out = sub_out + 20
                ag.set_tokens(input_tokens=ag_in, output_tokens=ag_out)
                return sub_in + ag_in, sub_out + ag_out
            if mode == "over_rollup_out" and sub_out > 0:
                ag_in = sub_in + 100
                ag_out = max(0, sub_out - rng.randint(1, sub_out))
                ag.set_tokens(input_tokens=ag_in, output_tokens=ag_out)
                return sub_in + ag_in, sub_out + ag_out
            return sub_in + pre_in, sub_out + pre_out

    n_roots = rng.randint(1, 4)
    for _ in range(n_roots):
        _emit_subtree(0)

    # Occasionally inject record_span with out-of-order start_ns or unknown parent.
    special = rng.random()
    if special < 0.08:
        early_ns = max(1, clock() - 50_000_000)
        session.record_span(
            Span(
                kind=SpanKind.LLM,
                name="chat late_record",
                model="model-x",
                start_ns=early_ns,
                end_ns=early_ns + 1_000_000,
                input_tokens=rng.choice([400, 800, 2400]),
                output_tokens=40,
            )
        )
    elif special < 0.14:
        now = clock()
        session.record_span(
            Span(
                parent_id="deadbeefcafebabe",
                kind=SpanKind.TOOL,
                name="execute_tool orphan",
                tool_name="orphan",
                start_ns=now,
                end_ns=now + 1_000_000,
            )
        )

    session.set_output("Completed.")


def test_randomized_differential_every_gate_2000_cases() -> None:
    """2,000 randomized trajectories produce identical gate-by-gate results with/without index."""
    num_cases = 2_000
    for seed in range(num_cases):
        def _run(incremental: bool, s: int = seed) -> tuple[Any, ...]:
            clock = SimClock(start_ns=1_000_000_000)
            registry = default_registry(max_latency_ms=600_000, max_tokens=20_000)
            return _run_with_gate_trace(
                lambda sess: _execute_random_case(s, sess, clock),
                incremental=incremental,
                registry=registry,
                clock=clock,
            )

        inc_passed, inc_blocked, inc_trace = _run(True)
        full_passed, full_blocked, full_trace = _run(False)
        assert (inc_passed, inc_blocked) == (full_passed, full_blocked), (
            f"outcome mismatch seed={seed}"
        )
        assert inc_trace == full_trace, f"gate trace mismatch seed={seed}"
