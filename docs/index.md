# agent-invariant-eval

Deterministic, fail-closed governance and evaluation for multi-agent workflows. **No LLM judge in the loop.**

`agent-invariant-eval` wraps any agent loop (LangGraph, CrewAI, or a raw API loop) and enforces
hard invariants on its inputs, tool calls, routing and final output. Every check is plain Python:
regular expressions, checksums, exact decimal comparison and graph analysis. The same trace always
produces the same verdict.

## What it does

1. **Runtime gate.** Block a run the moment it breaks an invariant, including pre-execution checks on tool inputs.
2. **Benchmark.** Replay a dataset across model configurations and report pass rate, cost and p95 latency with a Pareto optimal recommendation.
3. **Telemetry.** Emit verdicts and trajectory metrics as OpenTelemetry GenAI spans, to a JSON Lines file or over OTLP.

## Install

```bash
pip install agent-invariant-eval               # core library
pip install "agent-invariant-eval[all]"        # core + CLI + OTLP exporter
pip install "agent-invariant-eval[langgraph]"  # core + LangGraph for the LangGraph example
```

Requires Python 3.11 or newer. Core dependencies are `pydantic`, `opentelemetry-api`, and `opentelemetry-sdk`.

## Minimal example

```python
from agent_eval import EvaluationSession, InvariantViolation, default_registry

registry = default_registry(max_latency_ms=6000, max_tokens=20000)

try:
    with EvaluationSession("dispute", invariants=registry, model="my-model") as session:
        session.set_input({"message": "Refund TXN-1001"})
        with session.tool("ledger.get_transaction", input={"id": "TXN-1001"}) as call:
            call.set_output({"amount": 42.50})
        session.set_output("A refund of $2,199.90 has been issued.")
except InvariantViolation as exc:
    assert exc.report.blocked_at == "output"
    assert "numeric_grounding" in exc.report.violated_names
```

## Where to go next

- [Quickstart](quickstart.md): context manager, decorator, streaming and monitor mode.
- [When checks run](when-checks-run.md): input, pre-execution, span and output gates.
- [Invariants](invariants.md): built-in checks and how to write your own.
- [Performance](performance.md) and [Accuracy](accuracy.md): reproducible measurements from CI.
- [API reference](api.md): auto-generated from package docstrings.
