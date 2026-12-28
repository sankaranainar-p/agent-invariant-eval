# OpenTelemetry

Each evaluated run becomes one trace. Payloads (prompts, tool arguments, completions) are never
exported. Only names, timings, token counts, verdicts and masked evidence leave the process.

Verified in CI against OpenTelemetry Collector 0.166.0 (`tests/otel/verify_collector.py`).

## Span mapping

| Source | OTel span name | Attributes |
|---|---|---|
| Session | `invoke_agent {session name}` (root) | `gen_ai.operation.name=invoke_agent`, `gen_ai.agent.name`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens`, `agent_eval.trace_id`, `agent_eval.expected_span_count` |
| Agent span | `invoke_agent {agent}` | `gen_ai.operation.name=invoke_agent`, `gen_ai.agent.name`, `gen_ai.request.model`, `gen_ai.usage.input_tokens`, `gen_ai.usage.output_tokens` |
| Tool span | `execute_tool {tool}` | `gen_ai.operation.name=execute_tool`, `gen_ai.tool.name`, `gen_ai.agent.name` |
| Model span | `chat {model}` | `gen_ai.operation.name=chat`, `gen_ai.request.model`, token usage |
| Failed span | status `ERROR` | `error.type` |
| Every child span | | `agent_eval.span_id`, `agent_eval.seq` (when assigned), and `agent_eval.violations` when an invariant failed on it |

Verdicts and metrics sit on the root span:

| Item | Where | Attributes |
|---|---|---|
| Run verdict | root attributes | `agent_eval.verdict` (`pass`, `block` or `inconclusive`), `agent_eval.blocked_at`, `agent_eval.violations`, `agent_eval.violation_count`, `agent_eval.policy_hash` |
| Trajectory metrics | root attributes | `agent_eval.trajectory.latency_ms`, `.hops`, `.span_count`, `.tool_calls`, `.tool_errors`, `.total_tokens` |
| One invariant result | root event `gen_ai.evaluation.result` | `gen_ai.evaluation.name`, `gen_ai.evaluation.score.value` (omitted when inconclusive), `gen_ai.evaluation.score.label` (`pass`, `fail` or `inconclusive`), `gen_ai.evaluation.explanation`, `agent_eval.severity`, `agent_eval.stage`, `agent_eval.evidence`, `agent_eval.metric.*` |

## Exporting spans

Use `JsonFileSpanExporter` for local inspection or `make_otlp_exporter()` to send traces over OTLP
HTTP to any OpenTelemetry Collector or observability backend.

```python
import tempfile
from pathlib import Path
from agent_eval import EvaluationSession, default_registry
from agent_eval.telemetry import JsonFileSpanExporter, TelemetryEmitter

registry = default_registry()

with tempfile.TemporaryDirectory() as tmpdir:
    out_file = Path(tmpdir) / "otel_spans.jsonl"
    with TelemetryEmitter(
        exporters=[JsonFileSpanExporter(out_file)],
        service_name="payment-dispute-agent",
    ) as emitter:
        with EvaluationSession("dispute", invariants=registry, emitter=emitter) as session:
            with session.tool("ledger.get_transaction") as call:
                call.set_output({"amount": 42.50})
            session.set_output("A refund of $42.50 has been issued.")
    assert out_file.exists() and out_file.stat().st_size > 0
```

To configure OTLP export in production:

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT="http://otel-collector:4318"
export OTEL_EXPORTER_OTLP_HEADERS="Authorization=Api-Token <token>"
```
