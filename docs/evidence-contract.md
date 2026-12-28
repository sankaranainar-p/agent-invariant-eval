# Evidence contract

Without an evidence contract, missing trace data (dropped tool spans, zeroed token counts,
missing clocks, cleared outputs) leaves content and topology invariants with nothing to reject,
so a broken run can silently pass.

`EvidenceContract` declares what evidence must be present before a run is allowed to pass.
`EvidenceComplete` (`evidence_complete`) checks the contract at `Stage.OUTPUT` and returns an
`inconclusive` verdict (`report.passed == False`) listing every gap it finds. With
`enforce=True`, `InvariantViolation` is raised and the output is withheld just like a `block`.

## Runnable example

```python
from agent_eval import (
    EvaluationSession,
    EvidenceContract,
    InvariantViolation,
    default_registry,
)

contract = EvidenceContract(
    required_agents=("triage", "resolution"),
    required_tools={"ledger.get_transaction": 1},
    token_agents=("triage", "resolution"),
)
registry = default_registry(max_latency_ms=5000, evidence=contract)

# Incomplete run: resolution never ran and triage reported no tokens -> inconclusive.
try:
    with EvaluationSession("dispute", invariants=registry) as session:
        session.set_input({"msg": "Refund TXN-1"})
        with session.agent("triage"):
            with session.tool("ledger.get_transaction", input={"id": "TXN-1"}) as call:
                call.set_output({"amount": 42.50})
        session.set_output("Your refund of $42.50 has been issued.")
    raise AssertionError("expected InvariantViolation")
except InvariantViolation as exc:
    assert exc.report.verdict == "inconclusive"
    assert exc.report.passed is False
    assert "evidence_complete" in exc.report.violated_names

# Complete run: all required agents, tools, tokens, clocks and outputs present -> pass.
with EvaluationSession("dispute", invariants=registry) as session:
    session.set_input({"msg": "Refund TXN-1"})
    with session.agent("triage") as triage:
        triage.set_tokens(input_tokens=600, output_tokens=80)
        with session.tool("ledger.get_transaction", input={"id": "TXN-1"}) as call:
            call.set_output({"amount": 42.50})
    with session.agent("resolution") as res:
        res.set_tokens(input_tokens=700, output_tokens=90)
    session.set_output("Your refund of $42.50 has been issued.")

assert session.report is not None
assert session.report.verdict == "pass"
```

## Contract fields

| Field | Default | What it checks |
|---|---|---|
| `required_agents` | `()` | Agent names that must appear in `agent_spans()` |
| `required_tools` | `{}` | Tool name to minimum call count (each >= 1) |
| `required_tool_fields` | `{}` | Tool name to dot-separated output paths required on every `OK` call |
| `void_tools` | `()` | Tools that legally return `None` (exempt from `require_tool_outputs`) |
| `require_input` | `True` | `trajectory.input` is not `None` |
| `require_output` | `True` | `trajectory.final_output` is not `None` |
| `require_closed_spans` | `True` | Every span has `end_ns` set |
| `require_timestamps` | `True` | Every span has `start_ns > 0`, and trajectory `start_ns`/`end_ns` are present and bracket all spans |
| `require_tool_outputs` | `True` | Every `OK` tool span (except `void_tools`) has `output` set (failed `ERROR` tool spans are evidence, not gaps) |
| `token_agents` | `()` | Agents whose `chat` spans must report `input_tokens > 0` and whose agent spans must report own tokens or have only token-bearing `chat` descendants |
| `require_span_accounting` | `True` | `expected_span_count` matches `len(spans)` and `seq` covers `0..N-1` without holes or duplicates |

## Limits

* **Span accounting is for accidental loss, not tampering.** `EvaluationSession` assigns
  monotonic `Span.seq` values starting at `0` and sets `Trajectory.expected_span_count` before
  `Stage.OUTPUT`. This catches spans lost or duplicated after recording, but it cannot detect a
  span the framework never recorded (use `required_agents` and `required_tools` for that) and
  is not tamper proof.
* **Plausible corrupt values are not detected.** If a tool output is altered from `42.5` to
  `425.0` before recording and the final answer quotes `$425.00`, all structural and grounding
  evidence is consistent and the run passes.
* **Experiment baseline mode.** Pass `assert_evidence_complete(contract, severity=Severity.WARN)`
  to record gaps as `inconclusive` without blocking release.
