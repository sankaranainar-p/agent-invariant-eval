# Invariants

`default_registry()` registers eight deterministic invariants covering compliance and workflow
topology.

| Name | Factory | Stages | What it asserts |
|---|---|---|---|
| `no_pii` | `assert_no_pii()` | input, span, output | No SSN, ABA routing number, Aadhaar/VID, IBAN, email or secret in any payload |
| `pci_compliant` | `assert_pci_compliant()` | input, span, output | No Luhn-valid PAN (13 to 19 digits) and no CVV pattern |
| `numeric_grounding` | `assert_numeric_grounding()` | output | Every monetary figure in the answer exists in a tool output |
| `sla_bounds` | `assert_sla_bounds(max_latency_ms, max_tokens)` | span, output | Latency and token budgets |
| `valid_span_dag` | `assert_valid_dag()` | span, output | Unique span ids, known parents, no parent cycles |
| `no_routing_loops` | `assert_no_routing_loops(max_hops)` | span, output | Handoffs within `max_hops`, no directed handoff taken more than `max_edge_repeats` times |
| `no_context_bloat` | `assert_no_context_bloat()` | span, output | Input token growth across handoffs within `max_growth_factor` of a floored baseline |
| `no_swallowed_tool_failures` | `assert_no_swallowed_tool_failures()` | output | Every failed tool call was retried, handled or acknowledged |

Opt-in governance invariants (register explicitly when needed):

| Name | Factory | Stages | What it asserts |
|---|---|---|---|
| `tool_policy` | `assert_tool_policy(...)` | span (pre-execution), output | Global/per-agent tool allowlists/denylists, per-tool call caps, numeric argument upper bounds, and URL hostname allowlists |
| `tool_sequence` | `assert_tool_sequence(prerequisites=...)` | span (pre-execution), output | Protected tools cannot execute until required prerequisite tools have succeeded |
| `no_hidden_instructions` | `assert_no_hidden_instructions(...)` | input, span, output | No invisible Unicode tag smuggling, bidi overrides, excessive zero-width runs, or forbidden structural patterns |
| `evidence_complete` | `assert_evidence_complete(contract)` | output | Verifies required agents, tools, tokens, timestamps, outputs and span accounting; returns `inconclusive` on gaps |

## Writing your own invariant

Subclass `BaseInvariant` and implement `check(self, trajectory, stage)`. `check` must be a pure
function of the trajectory and must tolerate partial trajectories at `Stage.INPUT` and `Stage.SPAN`.

```python
from agent_eval import BaseInvariant, EvaluationSession, InvariantViolation, Stage, default_registry

class RefundCap(BaseInvariant):
    name = "refund_cap"
    stages = frozenset({Stage.OUTPUT})

    def check(self, trajectory, stage):
        for span in trajectory.tool_spans():
            if (
                span.tool_name == "refund.issue"
                and isinstance(span.input, dict)
                and span.input.get("amount", 0) > 500
            ):
                return self.fail(
                    stage,
                    "refund above 500 needs human approval",
                    span_ids=[span.span_id],
                )
        return self.ok(stage)

registry = default_registry().register(RefundCap())

try:
    with EvaluationSession("dispute", invariants=registry) as session:
        with session.tool("refund.issue", input={"amount": 750}) as call:
            call.set_output({"amount": 750})
        session.set_output("Issued a refund of $750.")
    raise AssertionError("expected RefundCap violation")
except InvariantViolation as exc:
    assert "refund_cap" in exc.report.violated_names
```

## Policy fingerprinting

Every `EvalReport` includes a `policy` snapshot listing the registered invariants and their settings
in registration order, plus a deterministic SHA-256 `policy_hash`. Reordering invariants or changing
any setting produces a new hash.

```python
from agent_eval import default_registry

p1 = default_registry(max_latency_ms=5000).policy()
p2 = default_registry(max_latency_ms=10000).policy()
assert p1.policy_hash != p2.policy_hash
```
