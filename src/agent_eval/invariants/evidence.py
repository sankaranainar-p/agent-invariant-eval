"""Evidence completeness contract and invariant.

When trace evidence is missing (dropped spans, zeroed tokens, missing clocks,
cleared outputs), content and topology invariants may find nothing to reject
and return ``ok``. :class:`EvidenceComplete` closes that gap by checking a
declared :class:`EvidenceContract` at ``Stage.OUTPUT`` and returning an
``inconclusive`` verdict whenever required evidence is absent.
"""

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from agent_eval.invariants.base import BaseInvariant, _canonical_value
from agent_eval.schemas import AssertionResult, Severity, SpanKind, SpanStatus, Stage, Trajectory


class EvidenceContract(BaseModel):
    """Declared trace evidence that must be present before a run can pass."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    required_agents: tuple[str, ...] = ()
    required_tools: dict[str, int] = Field(default_factory=dict)
    require_input: bool = True
    require_output: bool = True
    require_closed_spans: bool = True
    require_timestamps: bool = True
    require_tool_outputs: bool = True
    token_agents: tuple[str, ...] = ()
    require_span_accounting: bool = True

    @model_validator(mode="after")
    def _validate_fields(self) -> EvidenceContract:
        for agent in self.required_agents:
            if not agent or not agent.strip():
                raise ValueError("required_agents entries must not be empty")
        for agent in self.token_agents:
            if not agent or not agent.strip():
                raise ValueError("token_agents entries must not be empty")
        for tool, count in self.required_tools.items():
            if not tool or not tool.strip():
                raise ValueError("required_tools keys must not be empty")
            if count < 1:
                raise ValueError(f"required_tools[{tool!r}] must be >= 1, got {count}")
        return self


class EvidenceComplete(BaseInvariant):
    """Verify that a trajectory contains all evidence required by a contract.

    Runs at ``Stage.OUTPUT`` only and returns an ``inconclusive`` result listing
    every missing piece of evidence. Evidence strings contain only agent names,
    tool names, field names and span ids, never payload values.
    """

    name: ClassVar[str] = "evidence_complete"
    stages: ClassVar[frozenset[Stage]] = frozenset({Stage.OUTPUT})

    def __init__(
        self,
        contract: EvidenceContract,
        *,
        severity: Severity = Severity.BLOCK,
    ) -> None:
        super().__init__(severity=severity)
        self.contract = contract

    def policy_settings(self) -> dict[str, Any]:
        return {"contract": _canonical_value(self.contract.model_dump(mode="json"))}

    def check(self, trajectory: Trajectory, stage: Stage) -> AssertionResult:
        c = self.contract
        gaps: list[str] = []
        span_ids: list[str] = []

        if c.require_input and trajectory.input is None:
            gaps.append("missing trajectory.input")
        if c.require_output and trajectory.final_output is None:
            gaps.append("missing trajectory.final_output")

        if c.required_agents:
            seen_agents = {s.agent_name or s.name for s in trajectory.agent_spans()}
            for agent in c.required_agents:
                if agent not in seen_agents:
                    gaps.append(f"missing required agent: {agent}")

        if c.required_tools:
            tool_counts: dict[str, int] = {}
            for span in trajectory.tool_spans():
                tool_name = span.tool_name or span.name
                tool_counts[tool_name] = tool_counts.get(tool_name, 0) + 1
            for tool, minimum in c.required_tools.items():
                observed = tool_counts.get(tool, 0)
                if observed < minimum:
                    gaps.append(
                        f"missing required tool: {tool} (observed {observed}, required {minimum})"
                    )

        if c.require_closed_spans:
            for span in trajectory.spans:
                if span.end_ns is None:
                    gaps.append(f"unclosed span {span.span_id}: end_ns is None")
                    span_ids.append(span.span_id)

        if c.require_timestamps:
            for span in trajectory.spans:
                if span.start_ns == 0:
                    gaps.append(f"missing timestamp on span {span.span_id}: start_ns is 0")
                    span_ids.append(span.span_id)

        if c.require_tool_outputs:
            for span in trajectory.tool_spans():
                # Failed tool spans with status ERROR are evidence, not a gap.
                if span.status is SpanStatus.OK and span.output is None:
                    tool_name = span.tool_name or span.name
                    gaps.append(f"missing output on tool span {span.span_id}: {tool_name}")
                    span_ids.append(span.span_id)

        if c.token_agents:
            agent_tokens: dict[str, int] = {}
            for span in trajectory.spans:
                if span.kind in (SpanKind.AGENT, SpanKind.LLM):
                    span_agent = span.agent_name or (
                        span.name if span.kind is SpanKind.AGENT else None
                    )
                    if span_agent:
                        agent_tokens[span_agent] = (
                            agent_tokens.get(span_agent, 0) + span.input_tokens
                        )
            for agent in c.token_agents:
                if agent_tokens.get(agent, 0) <= 0:
                    gaps.append(f"missing input tokens for agent: {agent}")

        if c.require_span_accounting:
            if trajectory.expected_span_count is None:
                gaps.append("missing trajectory.expected_span_count")
            elif len(trajectory.spans) != trajectory.expected_span_count:
                gaps.append(
                    f"span count mismatch: observed {len(trajectory.spans)}, "
                    f"expected {trajectory.expected_span_count}"
                )
            seen_seqs: set[int] = set()
            dup_seqs: list[int] = []
            for span in trajectory.spans:
                if span.seq is None:
                    gaps.append(f"missing seq on span {span.span_id}")
                    span_ids.append(span.span_id)
                elif span.seq in seen_seqs:
                    dup_seqs.append(span.seq)
                    span_ids.append(span.span_id)
                else:
                    seen_seqs.add(span.seq)
            if dup_seqs:
                gaps.append(f"duplicate span seq: {sorted(set(dup_seqs))}")
            expected = (
                trajectory.expected_span_count
                if trajectory.expected_span_count is not None
                else len(trajectory.spans)
            )
            missing_seqs = sorted(set(range(expected)) - seen_seqs)
            if missing_seqs:
                gaps.append(f"missing span seq: {missing_seqs}")
            out_of_range = sorted(s for s in seen_seqs if s < 0 or s >= expected)
            if out_of_range:
                gaps.append(f"out-of-range span seq: {out_of_range}")

        if gaps:
            return self.inconclusive(
                stage,
                f"{len(gaps)} evidence gap(s)",
                evidence=gaps,
                span_ids=span_ids,
                gaps=float(len(gaps)),
            )
        return self.ok(stage, "evidence complete", gaps=0.0)


def assert_evidence_complete(
    contract: EvidenceContract,
    *,
    severity: Severity = Severity.BLOCK,
) -> EvidenceComplete:
    return EvidenceComplete(contract, severity=severity)
