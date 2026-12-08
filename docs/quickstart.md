# Quickstart

## Context manager

Use `EvaluationSession` when you own the agent loop:

```python
from agent_eval import EvaluationSession, default_registry

registry = default_registry(max_latency_ms=6000, max_tokens=20000)

with EvaluationSession("dispute", invariants=registry, model="my-model") as session:
    session.set_input({"message": "Refund TXN-1001"})

    with session.agent("triage") as step:
        step.set_tokens(input_tokens=350, output_tokens=60)

    with session.tool("ledger.get_transaction", input={"id": "TXN-1001"}) as call:
        call.set_output({"amount": 42.50})

    session.set_output("A refund of $42.50 has been issued.")

assert session.report.passed
```

## Decorator

Use `@evaluate_agent` to wrap a function, async function, generator or async generator.
Under concurrent requests, use `with_report()` so each caller receives its own `EvalReport`:

```python
from agent_eval import EvaluationSession, default_registry, evaluate_agent

registry = default_registry()

@evaluate_agent(invariants=registry)
def answer_dispute(message: str, session: EvaluationSession) -> str:
    with session.tool("ledger.get_transaction") as call:
        call.set_output({"amount": 42.50})
    return "A refund of $42.50 has been issued."

answer, report = answer_dispute.with_report("Refund TXN-1001")
assert answer == "A refund of $42.50 has been issued."
assert report.passed
```

## Streaming

A generator agent is evaluated as a whole stream. By default (`stream="buffer"`), chunks are
collected inside the session, checked at the output gate, and yielded only if the run passes:

```python
from agent_eval import EvaluationSession, default_registry, evaluate_agent

registry = default_registry()

@evaluate_agent(invariants=registry, stream="buffer")
def stream_answer(message: str, session: EvaluationSession):
    with session.tool("ledger.get_transaction") as call:
        call.set_output({"amount": 42.50})
    yield "A refund of "
    yield "$42.50 has been issued."

chunks = list(stream_answer("Refund TXN-1001"))
assert "".join(chunks) == "A refund of $42.50 has been issued."
```

## Single assertions

Every `assert_*` factory can also be called directly on a value:

```python
from agent_eval import InvariantViolation, assert_no_pii, assert_pci_compliant

assert_pci_compliant()("card ending 1111")

try:
    assert_no_pii()("contact jane.doe@example.com")
    raise AssertionError("expected violation")
except InvariantViolation:
    pass
```

## Monitor mode

Pass `enforce=False` to record violations without raising `InvariantViolation`:

```python
from agent_eval import EvaluationSession, default_registry

registry = default_registry()

with EvaluationSession("shadow", invariants=registry, enforce=False) as session:
    session.set_input({"message": "Refund TXN-1001"})
    session.set_output("Contact jane.doe@example.com for your refund.")

assert not session.report.passed
assert "no_pii" in session.report.violated_names
```
