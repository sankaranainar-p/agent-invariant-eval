"""Invariants: deterministic, fail-closed assertions over agent trajectories."""

from __future__ import annotations

from agent_eval.invariants.base import BaseInvariant, InvariantRegistry, InvariantViolation
from agent_eval.invariants.compliance import (
    BUILTIN_PII_KINDS,
    Finding,
    IbanDetector,
    NoPII,
    NumericGrounding,
    PCICompliant,
    PiiDetector,
    assert_no_pii,
    assert_numeric_grounding,
    assert_pci_compliant,
    compile_context_pattern,
    extract_monetary_figures,
    find_pci,
    find_pii,
    find_unparseable_money,
    has_context_keyword,
    iban_valid,
    known_card_bin,
    luhn_valid,
    mask_pci,
    mask_pii,
    verhoeff_valid,
)
from agent_eval.invariants.evidence import (
    EvidenceComplete,
    EvidenceContract,
    assert_evidence_complete,
)
from agent_eval.invariants.governance import (
    NoHiddenInstructions,
    ToolPolicy,
    ToolSequence,
    assert_no_hidden_instructions,
    assert_tool_policy,
    assert_tool_sequence,
    find_hidden_instructions,
)
from agent_eval.invariants.topology import (
    NoContextBloat,
    NoRoutingLoops,
    NoSwallowedToolFailures,
    SLABounds,
    ValidSpanDAG,
    assert_no_context_bloat,
    assert_no_routing_loops,
    assert_no_swallowed_tool_failures,
    assert_sla_bounds,
    assert_valid_dag,
    find_cycle,
)


def default_registry(
    *,
    max_latency_ms: float | None = None,
    max_tokens: int | None = None,
    max_hops: int = 8,
    evidence: EvidenceContract | None = None,
) -> InvariantRegistry:
    """The financial-grade default set. SLA bounds and evidence checks are added when given."""
    registry = InvariantRegistry(
        [
            assert_no_pii(),
            assert_pci_compliant(),
            assert_numeric_grounding(),
            assert_valid_dag(),
            assert_no_routing_loops(max_hops=max_hops),
            assert_no_context_bloat(),
            assert_no_swallowed_tool_failures(),
        ]
    )
    if max_latency_ms is not None or max_tokens is not None:
        registry.register(assert_sla_bounds(max_latency_ms=max_latency_ms, max_tokens=max_tokens))
    if evidence is not None:
        registry.register(assert_evidence_complete(evidence))
    return registry


__all__ = [
    "BUILTIN_PII_KINDS",
    "BaseInvariant",
    "EvidenceComplete",
    "EvidenceContract",
    "Finding",
    "IbanDetector",
    "InvariantRegistry",
    "InvariantViolation",
    "NoContextBloat",
    "NoHiddenInstructions",
    "NoPII",
    "NoRoutingLoops",
    "NoSwallowedToolFailures",
    "NumericGrounding",
    "PCICompliant",
    "PiiDetector",
    "SLABounds",
    "ToolPolicy",
    "ToolSequence",
    "ValidSpanDAG",
    "assert_evidence_complete",
    "assert_no_context_bloat",
    "assert_no_hidden_instructions",
    "assert_no_pii",
    "assert_no_routing_loops",
    "assert_no_swallowed_tool_failures",
    "assert_numeric_grounding",
    "assert_pci_compliant",
    "assert_sla_bounds",
    "assert_tool_policy",
    "assert_tool_sequence",
    "assert_valid_dag",
    "compile_context_pattern",
    "default_registry",
    "extract_monetary_figures",
    "find_cycle",
    "find_hidden_instructions",
    "find_pci",
    "find_pii",
    "find_unparseable_money",
    "has_context_keyword",
    "iban_valid",
    "known_card_bin",
    "luhn_valid",
    "mask_pci",
    "mask_pii",
    "verhoeff_valid",
]
