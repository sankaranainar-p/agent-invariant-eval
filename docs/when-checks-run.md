# When checks run

`EvaluationSession` evaluates registered invariants at four points in an execution so bad inputs,
unsafe tool calls, runaway routing and ungrounded answers are stopped as early as possible.

| Stage | When it fires | Which invariants run |
|---|---|---|
| Input (`Stage.INPUT`) | On `session.set_input()`, before any agent or tool code runs | `no_pii`, `pci_compliant` |
| Pre-execution (`Stage.SPAN`) | When any span (`agent`, `tool`, `llm`) opens with `input` set, before the `with` body runs | `no_pii`, `pci_compliant`, `valid_span_dag`, `no_routing_loops`, `no_context_bloat`, `sla_bounds` |
| Span (`Stage.SPAN`) | When a span exits, or immediately in `session.record_span()` | `no_pii`, `pci_compliant`, `valid_span_dag`, `no_routing_loops`, `no_context_bloat`, `sla_bounds` |
| Output (`Stage.OUTPUT`) | On session exit or `session.finalize()`, before the final output is returned | All registered invariants (including `numeric_grounding`, `no_swallowed_tool_failures` and `evidence_complete`) |

## Pre-execution blocking

Because `Stage.SPAN` runs on span open whenever `input` is provided, a violating tool call is
stopped before the body of the `with session.tool(...)` block executes:

```python
from agent_eval import EvaluationSession, InvariantViolation, default_registry

side_effect_ran = False
registry = default_registry()

try:
    with EvaluationSession("dispute", invariants=registry) as session:
        session.set_input({"message": "Look up customer"})
        with session.tool("crm.lookup", input={"ssn": "123-45-6789"}):
            side_effect_ran = True
except InvariantViolation as exc:
    assert exc.report.blocked_at == "span"

assert not side_effect_ran
```

## Fail-closed guarantees

Anything other than a clean, explicit pass is treated as a failure:

| Situation | Outcome |
|---|---|
| An invariant raises an exception | Recorded as a failed, blocking assertion |
| An invariant returns the wrong type | Recorded as failed |
| The registry is empty | Failed (`registry_not_empty`) |
| The trajectory is completely empty | Inconclusive (`trace_not_empty`, `passed=False`) |
| Required trace evidence is missing (with `EvidenceContract`) | Inconclusive (`evidence_complete`, `passed=False`) |
| The wrapped agent raises | Run fails (`agent_completed_without_error`), exception propagates |
| A blocking invariant fails or is inconclusive with `enforce=True` | `InvariantViolation` is raised, output is not released |
| Telemetry export fails | Logged; the verdict is unchanged |
