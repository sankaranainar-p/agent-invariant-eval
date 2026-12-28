"""Evidence completeness contract and invariant.

When trace evidence is missing (dropped spans, zeroed tokens, missing clocks,
cleared outputs), content and topology invariants may find nothing to reject
and return ``ok``. :class:`EvidenceComplete` closes that gap by checking a
declared :class:`EvidenceContract` at ``Stage.OUTPUT`` and returning an
``inconclusive`` verdict whenever required evidence is absent.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, ClassVar

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from agent_eval.invariants.base import BaseInvariant, _canonical_value
from agent_eval.invariants.compliance import _extract_field_path
from agent_eval.schemas import (
    AssertionResult,
    Severity,
    Span,
    SpanKind,
    SpanStatus,
    Stage,
    Trajectory,
)

_MAX_REPORTED_MISSING_SEQS = 10


def _empty_int_map() -> Mapping[str, int]:
    return MappingProxyType({})


def _empty_fields_map() -> Mapping[str, tuple[str, ...]]:
    return MappingProxyType({})


class EvidenceContract(BaseModel):
    """Declared trace evidence that must be present before a run can pass."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    required_agents: tuple[str, ...] = ()
    required_tools: Mapping[str, int] = Field(default_factory=_empty_int_map)
    required_tool_fields: Mapping[str, tuple[str, ...]] = Field(default_factory=_empty_fields_map)
    void_tools: tuple[str, ...] = ()
    require_input: bool = True
    require_output: bool = True
    require_closed_spans: bool = True
    require_timestamps: bool = True
    require_tool_outputs: bool = True
    token_agents: tuple[str, ...] = ()
    require_span_accounting: bool = True

    @field_validator("required_tools", mode="after")
    @classmethod
    def _freeze_required_tools(cls, value: Mapping[str, int]) -> Mapping[str, int]:
        return MappingProxyType(dict(value))

    @field_validator("required_tool_fields", mode="after")
    @classmethod
    def _freeze_required_tool_fields(
        cls, value: Mapping[str, tuple[str, ...]]
    ) -> Mapping[str, tuple[str, ...]]:
        return MappingProxyType({k: tuple(v) for k, v in value.items()})

    @field_serializer("required_tools")
    def _serialize_required_tools(self, value: Mapping[str, int]) -> dict[str, int]:
        return dict(value)

    @field_serializer("required_tool_fields")
    def _serialize_required_tool_fields(
        self, value: Mapping[str, tuple[str, ...]]
    ) -> dict[str, list[str]]:
        return {k: list(v) for k, v in value.items()}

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
        for tool in self.void_tools:
            if not tool or not tool.strip():
                raise ValueError("void_tools entries must not be empty")
        for tool, paths in self.required_tool_fields.items():
            if not tool or not tool.strip():
                raise ValueError("required_tool_fields keys must not be empty")
            if not paths:
                raise ValueError(f"required_tool_fields[{tool!r}] must list at least one path")
            for path in paths:
                if not path or any(not seg.strip() for seg in path.split(".")):
                    raise ValueError(f"invalid field path {path!r} for tool {tool!r}")
        overlap = sorted(set(self.void_tools) & set(self.required_tool_fields))
        if overlap:
            raise ValueError(
                f"tools cannot appear in both void_tools and required_tool_fields: {overlap}"
            )
        return self


def _chat_descendants(root_id: str, children: Mapping[str, list[Span]]) -> list[Span]:
    result: list[Span] = []
    visited: set[str] = {root_id}
    stack = list(children.get(root_id, ()))
    while stack:
        span = stack.pop()
        if span.span_id in visited:
            continue
        visited.add(span.span_id)
        if span.kind is SpanKind.AGENT:
            # Nested agent spans own their own chat descendants.
            continue
        if span.kind is SpanKind.LLM:
            result.append(span)
        stack.extend(children.get(span.span_id, ()))
    return result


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
            if trajectory.start_ns == 0:
                gaps.append("missing trajectory.start_ns: 0")
            if trajectory.end_ns is None:
                gaps.append("missing trajectory.end_ns: None")
            span_starts: list[int] = []
            span_ends: list[int] = []
            for span in trajectory.spans:
                if span.start_ns == 0:
                    gaps.append(f"missing timestamp on span {span.span_id}: start_ns is 0")
                    span_ids.append(span.span_id)
                else:
                    span_starts.append(span.start_ns)
                if span.end_ns is not None:
                    span_ends.append(span.end_ns)
            if trajectory.start_ns > 0 and span_starts and trajectory.start_ns > min(span_starts):
                gaps.append("inconsistent trajectory.start_ns: after earliest span start")
            if trajectory.end_ns is not None and span_ends and trajectory.end_ns < max(span_ends):
                gaps.append("inconsistent trajectory.end_ns: before latest span end")

        void_set = set(c.void_tools)
        if c.require_tool_outputs or c.required_tool_fields:
            for span in trajectory.tool_spans():
                # Failed tool spans with status ERROR are evidence, not a gap.
                if span.status is not SpanStatus.OK:
                    continue
                tool_name = span.tool_name or span.name
                if c.require_tool_outputs and tool_name not in void_set and span.output is None:
                    gaps.append(f"missing output on tool span {span.span_id}: {tool_name}")
                    span_ids.append(span.span_id)
                if tool_name in c.required_tool_fields:
                    for path in c.required_tool_fields[tool_name]:
                        extracted = (
                            _extract_field_path(span.output, path)
                            if span.output is not None
                            else []
                        )
                        if not any(v is not None for v in extracted):
                            gaps.append(
                                f"missing required field {path!r} on tool span "
                                f"{span.span_id}: {tool_name}"
                            )
                            span_ids.append(span.span_id)

        if c.token_agents:
            children: dict[str, list[Span]] = {}
            for span in trajectory.spans:
                if span.parent_id is not None:
                    children.setdefault(span.parent_id, []).append(span)
            for agent in c.token_agents:
                agent_spans = [
                    s
                    for s in trajectory.spans
                    if s.kind is SpanKind.AGENT and (s.agent_name or s.name) == agent
                ]
                chat_spans_by_id: dict[str, Span] = {
                    s.span_id: s
                    for s in trajectory.spans
                    if s.kind is SpanKind.LLM and s.agent_name == agent
                }
                desc_by_agent_span: dict[str, list[Span]] = {}
                for agent_span in agent_spans:
                    desc_chats = _chat_descendants(agent_span.span_id, children)
                    desc_by_agent_span[agent_span.span_id] = desc_chats
                    for ch in desc_chats:
                        chat_spans_by_id.setdefault(ch.span_id, ch)
                if not agent_spans and not chat_spans_by_id:
                    gaps.append(f"missing input tokens for agent: {agent}")
                    continue
                for chat in chat_spans_by_id.values():
                    if chat.input_tokens <= 0:
                        gaps.append(
                            f"missing input tokens on chat span {chat.span_id} for agent: {agent}"
                        )
                        span_ids.append(chat.span_id)
                for agent_span in agent_spans:
                    if agent_span.input_tokens <= 0:
                        desc_chats = desc_by_agent_span[agent_span.span_id]
                        if not desc_chats or any(ch.input_tokens <= 0 for ch in desc_chats):
                            gaps.append(
                                f"missing input tokens on agent span "
                                f"{agent_span.span_id} for agent: {agent}"
                            )
                            span_ids.append(agent_span.span_id)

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
            in_range_count = sum(1 for s in seen_seqs if 0 <= s < expected)
            missing_total = expected - in_range_count
            if missing_total > 0:
                missing_sample: list[int] = []
                seq_cursor = 0
                while len(missing_sample) < _MAX_REPORTED_MISSING_SEQS and seq_cursor < expected:
                    if seq_cursor not in seen_seqs:
                        missing_sample.append(seq_cursor)
                    seq_cursor += 1
                if missing_total > len(missing_sample):
                    extra = missing_total - len(missing_sample)
                    gaps.append(f"missing span seq: {missing_sample} (+{extra} more)")
                else:
                    gaps.append(f"missing span seq: {missing_sample}")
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
