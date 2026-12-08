# Field-aware grounding

By default, `numeric_grounding` accepts any number anywhere in a tool's output. Pass
`authoritative_fields` to restrict grounding to specific dot-separated paths per tool (traversing
nested objects and lists of records).

```python
from agent_eval import (
    EvaluationSession,
    InvariantRegistry,
    InvariantViolation,
    assert_numeric_grounding,
)

grounding = assert_numeric_grounding(
    authoritative_fields={
        "ledger.get_transaction": ["refundable_amount"],
        "dealer.get_vehicle": ["pricing.verified_price"],
    },
    strict=True,  # unlisted tools ground nothing (default False)
)
registry = InvariantRegistry([grounding])

# Quoting refundable_amount passes:
with EvaluationSession("dispute", invariants=registry) as session:
    with session.tool("ledger.get_transaction") as call:
        call.set_output({"order_total": 250.00, "refundable_amount": 42.50})
    session.set_output("Your refundable amount is $42.50.")
assert session.report.passed

# Quoting order_total instead of refundable_amount fails closed:
try:
    with EvaluationSession("dispute", invariants=registry) as session:
        with session.tool("ledger.get_transaction") as call:
            call.set_output({"order_total": 250.00, "refundable_amount": 42.50})
        session.set_output("Your refund is $250.00.")
    raise AssertionError("expected violation")
except InvariantViolation as exc:
    assert "numeric_grounding" in exc.report.violated_names
```

## Notes

- A configured path that is missing from a listed tool's output fails closed when the final output
  contains at least one monetary figure (answers with no money pass).
- `strict=True` applies to tool outputs only: if `include_tool_inputs=True` is also set, every
  tool span's input still counts as a grounding source for both listed and unlisted tools.
