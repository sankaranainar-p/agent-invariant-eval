# Using with an LLM judge

Use an LLM judge for subjective qualities (tone, helpfulness) and hard invariants for things that
must never ship (PII, card numbers, invented amounts). Register the judge as a `BaseInvariant` with
`Severity.WARN` so its score and explanation appear in the same `EvalReport` and OpenTelemetry trace.

```python
from agent_eval import (
    BaseInvariant,
    EvaluationSession,
    InvariantViolation,
    Severity,
    Stage,
    default_registry,
)

def stub_tone_judge(text: str) -> float:
    return 0.9 if "thank you" in text.lower() else 0.4

class ToneJudge(BaseInvariant):
    name = "tone_judge"
    stages = frozenset({Stage.OUTPUT})

    def check(self, trajectory, stage):
        score = stub_tone_judge(str(trajectory.final_output or ""))
        if score < 0.7:
            return self.fail(stage, f"low tone score {score:.2f}", score=score)
        return self.ok(stage, f"tone score {score:.2f}", score=score)

registry = default_registry().register(ToneJudge(severity=Severity.WARN))

# Blunt tone warns, but the run still passes:
with EvaluationSession("dispute", invariants=registry) as session:
    with session.tool("ledger.get_transaction") as call:
        call.set_output({"amount": 42.50})
    session.set_output("Refund of $42.50 issued.")
assert session.report.passed

# An invented amount is still blocked regardless of tone:
try:
    with EvaluationSession("dispute", invariants=registry) as session:
        with session.tool("ledger.get_transaction") as call:
            call.set_output({"amount": 42.50})
        session.set_output("Thank you! Refund of $425.00 issued.")
    raise AssertionError("expected violation")
except InvariantViolation as exc:
    assert "numeric_grounding" in exc.report.violated_names
```
