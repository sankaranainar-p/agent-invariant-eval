"""End-to-end OTLP export verification against a real OpenTelemetry Collector.

Expects OTEL_EXPORTER_OTLP_ENDPOINT to point at a running OpenTelemetry Collector with a file
exporter writing OTLP JSON lines to the path passed via --traces-file.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from agent_eval import EvaluationSession, InvariantViolation, default_registry
from agent_eval.telemetry import TelemetryEmitter, make_otlp_exporter


def _attr_map(attrs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for item in attrs:
        key = item.get("key")
        val = item.get("value", {})
        if not key or not isinstance(val, dict):
            continue
        if "stringValue" in val:
            out[key] = val["stringValue"]
        elif "intValue" in val:
            out[key] = int(val["intValue"])
        elif "doubleValue" in val:
            out[key] = float(val["doubleValue"])
        elif "boolValue" in val:
            out[key] = bool(val["boolValue"])
        elif "arrayValue" in val:
            out[key] = val["arrayValue"].get("values", [])
    return out


def _collect_spans(path: Path) -> list[dict[str, Any]]:
    spans: list[dict[str, Any]] = []
    if not path.exists():
        return spans
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        batch = json.loads(line)
        for rs in batch.get("resourceSpans", []):
            for ss in rs.get("scopeSpans", []):
                spans.extend(ss.get("spans", []))
    return spans


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Verify OTLP export through a real OTel Collector."
    )
    parser.add_argument("--traces-file", type=Path, required=True)
    args = parser.parse_args()

    registry = default_registry(max_latency_ms=30_000, max_tokens=50_000)
    expected_span_ids: set[str] = set()

    with TelemetryEmitter(
        batch_exporters=[make_otlp_exporter()],
        service_name="agent-invariant-eval-ci",
    ) as emitter:
        # 1. Passing run
        with EvaluationSession(
            "dispute_pass", invariants=registry, model="ci-model", emitter=emitter
        ) as session:
            session.set_input({"message": "Refund TXN-1001"})
            with session.agent("triage") as step:
                step.set_tokens(input_tokens=120, output_tokens=30)
                with session.tool("ledger.get_transaction", input={"id": "TXN-1001"}) as call:
                    call.set_output({"amount": 42.50})
            session.set_output("A refund of $42.50 has been issued.")
        for sp in session.trajectory.spans:
            expected_span_ids.add(sp.span_id.lower())

        # 2. Blocked run (ungrounded refund)
        try:
            with EvaluationSession(
                "dispute_block", invariants=registry, model="ci-model", emitter=emitter
            ) as blocked_session:
                blocked_session.set_input({"message": "Refund TXN-1002"})
                with blocked_session.agent("resolution") as step:
                    step.set_tokens(input_tokens=200, output_tokens=45)
                    with blocked_session.tool(
                        "ledger.get_transaction", input={"id": "TXN-1002"}
                    ) as call:
                        call.set_output({"amount": 42.50})
                blocked_session.set_output("A refund of $2,199.90 has been issued.")
        except InvariantViolation:
            pass
        else:
            raise AssertionError("Expected InvariantViolation for ungrounded refund")
        for sp in blocked_session.trajectory.spans:
            expected_span_ids.add(sp.span_id.lower())

    # Wait up to 15 seconds for the Collector file exporter to flush all spans.
    deadline = time.monotonic() + 15.0
    spans: list[dict[str, Any]] = []
    while time.monotonic() < deadline:
        spans = _collect_spans(args.traces_file)
        if len(spans) >= 6:
            break
        time.sleep(0.5)

    assert len(spans) >= 6, f"Expected >= 6 exported spans, got {len(spans)}"

    names = [s.get("name", "") for s in spans]
    assert any(n.startswith("invoke_agent ") for n in names), f"Missing invoke_agent spans: {names}"
    assert any(n.startswith("execute_tool ") for n in names), f"Missing execute_tool spans: {names}"

    # Verify GenAI attributes on invoke_agent and execute_tool spans.
    found_agent_usage = False
    found_tool_op = False
    found_blocked_root = False
    exported_span_ids: set[str] = set()

    for sp in spans:
        sid = str(sp.get("spanId", "")).lower()
        if sid:
            exported_span_ids.add(sid)
        attrs = _attr_map(sp.get("attributes", []))
        name = sp.get("name", "")

        if name == "invoke_agent triage":
            assert attrs.get("gen_ai.operation.name") == "invoke_agent"
            assert attrs.get("gen_ai.usage.input_tokens") == 120
            assert attrs.get("gen_ai.usage.output_tokens") == 30
            found_agent_usage = True

        if name.startswith("execute_tool "):
            assert attrs.get("gen_ai.operation.name") == "execute_tool"
            found_tool_op = True

        if name == "invoke_agent dispute_block":
            assert attrs.get("gen_ai.operation.name") == "invoke_agent"
            assert attrs.get("gen_ai.usage.input_tokens") == 200
            assert attrs.get("gen_ai.usage.output_tokens") == 45
            assert attrs.get("agent_eval.verdict") == "block"
            events = sp.get("events", [])
            assert any(e.get("name") == "gen_ai.evaluation.result" for e in events), (
                f"Missing gen_ai.evaluation.result event on blocked root span: {events}"
            )
            found_blocked_root = True

    assert found_agent_usage, "Did not observe invoke_agent triage with expected token attributes"
    assert found_tool_op, "Did not observe execute_tool span with gen_ai.operation.name"
    assert found_blocked_root, "Did not observe blocked root span with verdict=block and eval event"

    missing_ids = expected_span_ids - exported_span_ids
    assert not missing_ids, f"Trajectory span IDs missing from Collector export: {missing_ids}"

    print(
        f"OTel Collector verification PASSED: {len(spans)} spans exported, "
        f"all {len(expected_span_ids)} trajectory span IDs matched, "
        f"GenAI attributes and blocked verdict/event verified."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
