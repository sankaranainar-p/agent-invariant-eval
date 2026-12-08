"""Verify incremental Trajectory indexing produces byte-identical reports."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import mock_agent
import pytest

from agent_eval import (
    EvaluationSession,
    InvariantViolation,
    SimClock,
    Span,
    SpanKind,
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
