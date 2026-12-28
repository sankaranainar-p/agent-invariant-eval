"""Core data model: spans, trajectories, assertion results and evaluation reports.

A trajectory is a set of spans linked by ``parent_id``. The parent links must
form a directed acyclic graph (a forest). Agent to agent routing is derived
from the start order of agent spans, and that routing graph is allowed to
contain cycles, which is exactly what the topology invariants look for.
"""

from __future__ import annotations

import heapq
import uuid
from collections import Counter
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, model_validator

AttributeValue = str | int | float | bool


class SpanKind(StrEnum):
    """Span kinds. Values are the OpenTelemetry GenAI operation names."""

    AGENT = "invoke_agent"
    TOOL = "execute_tool"
    LLM = "chat"


class SpanStatus(StrEnum):
    OK = "ok"
    ERROR = "error"


class Stage(StrEnum):
    """Points in an execution where invariants are evaluated."""

    INPUT = "input"    # before the agent runs
    SPAN = "span"      # at every span boundary (tool call, handoff, model call)
    OUTPUT = "output"  # on the final output, before it is released


class Severity(StrEnum):
    BLOCK = "block"  # failure blocks the execution
    WARN = "warn"    # failure is reported but does not block


def new_span_id() -> str:
    return uuid.uuid4().hex[:16]


def new_trace_id() -> str:
    return uuid.uuid4().hex


class Span(BaseModel):
    """One unit of work: an agent invocation, a tool execution or a model call."""

    model_config = ConfigDict(extra="forbid")

    span_id: str = Field(default_factory=new_span_id)
    parent_id: str | None = None
    seq: int | None = Field(default=None, ge=0)
    kind: SpanKind
    name: str
    agent_name: str | None = None
    tool_name: str | None = None
    model: str | None = None
    input: Any = None
    output: Any = None
    # Tokens used by this span. A parent that repeats (rolls up) the usage of
    # its children is deduplicated by Trajectory.token_attribution().
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    start_ns: int = Field(default=0, ge=0)
    end_ns: int | None = Field(default=None, ge=0)
    status: SpanStatus = SpanStatus.OK
    error: str | None = None
    attributes: dict[str, AttributeValue] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_times(self) -> Span:
        if self.end_ns is not None and self.end_ns < self.start_ns:
            raise ValueError("span end_ns is before start_ns")
        return self

    @property
    def latency_ms(self) -> float:
        if self.end_ns is None:
            return 0.0
        return (self.end_ns - self.start_ns) / 1e6

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class _TrajectoryIndex:
    """Incremental O(1) per-span index maintained during EvaluationSession runs.

    Falls back cleanly to full recomputation if spans are mutated externally,
    arrive out of timestamp order, fail DAG invariants, or have parent/child
    token roll-up overlap.
    """

    valid: bool = True
    indexed_count: int = 0
    dag_valid: bool = True
    seen_ids: set[str] = field(default_factory=set)
    parent_of: dict[str, str | None] = field(default_factory=dict)
    bloat_meta: dict[str, tuple[int, int]] = field(default_factory=dict)
    last_start_ns: int | None = None
    min_start_ns: int | None = None
    max_end_ns: int = 0
    tool_count: int = 0
    error_tool_ids: set[str] = field(default_factory=set)
    last_agent: str | None = None
    handoff_count: int = 0
    visit_counts: Counter[str] = field(default_factory=Counter)
    edge_counts: Counter[tuple[str, str]] = field(default_factory=Counter)
    max_visits: int = 0
    max_edge_repeats: int = 0
    cyclic: bool = False
    cyclic_dirty: bool = False
    tokens_dirty: bool = False
    raw_tokens: dict[str, tuple[int, int]] = field(default_factory=dict)
    below_tokens: dict[str, tuple[int, int]] = field(default_factory=dict)
    own_tokens: dict[str, tuple[int, int]] = field(default_factory=dict)
    sub_tokens: dict[str, tuple[int, int]] = field(default_factory=dict)
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    bloat_active: dict[str, int] = field(default_factory=dict)
    bloat_cumulative: int = 0
    bloat_min_start_heap: list[tuple[int, int, str]] = field(default_factory=list)
    bloat_max_heap: list[tuple[int, str]] = field(default_factory=list)

    def _set_bloat_input(self, span_id: str, new_in: int) -> None:
        meta = self.bloat_meta.get(span_id)
        if meta is None:
            return
        old_in = self.bloat_active.get(span_id, 0)
        if new_in == old_in:
            return
        self.bloat_cumulative += new_in - old_in
        if new_in > 0:
            self.bloat_active[span_id] = new_in
            if old_in == 0:
                start_ns, order_idx = meta
                heapq.heappush(self.bloat_min_start_heap, (start_ns, order_idx, span_id))
            heapq.heappush(self.bloat_max_heap, (-new_in, span_id))
        else:
            self.bloat_active.pop(span_id, None)

    def bloat_stats(self) -> tuple[int, int, int, int]:
        """Return ``(count, first_input, max_input, cumulative_input)`` in O(1) amortized."""
        count = len(self.bloat_active)
        if count == 0:
            return 0, 0, 0, 0
        while self.bloat_min_start_heap:
            _, _, sid = self.bloat_min_start_heap[0]
            if sid in self.bloat_active:
                first_input = self.bloat_active[sid]
                break
            heapq.heappop(self.bloat_min_start_heap)
        else:
            first_input = 0
        while self.bloat_max_heap:
            neg_val, sid = self.bloat_max_heap[0]
            if self.bloat_active.get(sid) == -neg_val:
                max_input = -neg_val
                break
            heapq.heappop(self.bloat_max_heap)
        else:
            max_input = 0
        return count, first_input, max_input, self.bloat_cumulative

    def _update_tokens(self, span: Span) -> None:
        if self.tokens_dirty:
            return
        sid = span.span_id
        cur_raw = (span.input_tokens, span.output_tokens)
        prev_raw = self.raw_tokens.get(sid, (0, 0))
        if cur_raw == prev_raw:
            return
        if cur_raw == (0, 0):
            self.raw_tokens.pop(sid, None)
        else:
            self.raw_tokens[sid] = cur_raw

        cur: str | None = sid
        while cur is not None:
            r_in, r_out = self.raw_tokens.get(cur, (0, 0))
            b_in, b_out = self.below_tokens.get(cur, (0, 0))
            if (b_in or b_out) and r_in >= b_in and r_out >= b_out:
                new_own_in = r_in - b_in
                new_own_out = r_out - b_out
            else:
                new_own_in = r_in
                new_own_out = r_out
            new_sub_in = b_in + new_own_in
            new_sub_out = b_out + new_own_out

            old_own_in, old_own_out = self.own_tokens.get(cur, (0, 0))
            d_own_in = new_own_in - old_own_in
            d_own_out = new_own_out - old_own_out
            if d_own_in or d_own_out:
                if new_own_in or new_own_out:
                    self.own_tokens[cur] = (new_own_in, new_own_out)
                else:
                    self.own_tokens.pop(cur, None)
                self.total_input_tokens += d_own_in
                self.total_output_tokens += d_own_out
                if d_own_in:
                    self._set_bloat_input(cur, new_own_in)

            old_sub_in, old_sub_out = self.sub_tokens.get(cur, (0, 0))
            d_sub_in = new_sub_in - old_sub_in
            d_sub_out = new_sub_out - old_sub_out
            if d_sub_in == 0 and d_sub_out == 0:
                break
            if new_sub_in or new_sub_out:
                self.sub_tokens[cur] = (new_sub_in, new_sub_out)
            else:
                self.sub_tokens.pop(cur, None)
            parent = self.parent_of.get(cur)
            if parent is not None:
                pb_in, pb_out = self.below_tokens.get(parent, (0, 0))
                nb_in = pb_in + d_sub_in
                nb_out = pb_out + d_sub_out
                if nb_in or nb_out:
                    self.below_tokens[parent] = (nb_in, nb_out)
                else:
                    self.below_tokens.pop(parent, None)
            cur = parent

    def append(self, span: Span) -> None:
        if not self.valid:
            return
        order_idx = self.indexed_count
        self.indexed_count += 1
        if self.last_start_ns is not None and span.start_ns < self.last_start_ns:
            self.valid = False
            return
        self.last_start_ns = span.start_ns
        if self.min_start_ns is None or span.start_ns < self.min_start_ns:
            self.min_start_ns = span.start_ns
        span_end = span.end_ns if span.end_ns is not None else span.start_ns
        if span_end > self.max_end_ns:
            self.max_end_ns = span_end

        if span.span_id in self.seen_ids or (
            span.parent_id is not None and span.parent_id not in self.seen_ids
        ):
            self.dag_valid = False
            self.tokens_dirty = True
        else:
            self.seen_ids.add(span.span_id)
            self.parent_of[span.span_id] = span.parent_id
            if span.kind in (SpanKind.AGENT, SpanKind.LLM):
                self.bloat_meta[span.span_id] = (span.start_ns, order_idx)

        if span.kind is SpanKind.TOOL:
            self.tool_count += 1
            if span.status is SpanStatus.ERROR:
                self.error_tool_ids.add(span.span_id)
        elif span.kind is SpanKind.AGENT:
            agent = span.agent_name or span.name
            if self.last_agent is None or self.last_agent != agent:
                if self.last_agent is not None:
                    edge = (self.last_agent, agent)
                    self.handoff_count += 1
                    self.edge_counts[edge] += 1
                    if self.edge_counts[edge] > self.max_edge_repeats:
                        self.max_edge_repeats = self.edge_counts[edge]
                    if self.edge_counts[edge] == 1:
                        self.cyclic_dirty = True
                self.last_agent = agent
                self.visit_counts[agent] += 1
                if self.visit_counts[agent] > self.max_visits:
                    self.max_visits = self.visit_counts[agent]

        if span.input_tokens or span.output_tokens:
            self._update_tokens(span)

    def update(self, span: Span) -> None:
        if not self.valid:
            return
        if span.span_id not in self.seen_ids or self.parent_of.get(span.span_id) != span.parent_id:
            self.valid = False
            return
        span_end = span.end_ns if span.end_ns is not None else span.start_ns
        if span_end > self.max_end_ns:
            self.max_end_ns = span_end
        if span.kind is SpanKind.TOOL:
            if span.status is SpanStatus.ERROR:
                self.error_tool_ids.add(span.span_id)
            else:
                self.error_tool_ids.discard(span.span_id)
        self._update_tokens(span)


class Trajectory(BaseModel):
    """A full (or in progress) agent execution trace."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(default_factory=new_trace_id)
    name: str = "agent"
    model: str | None = None
    input: Any = None
    final_output: Any = None
    spans: list[Span] = Field(default_factory=list)
    start_ns: int = Field(default=0, ge=0)
    end_ns: int | None = Field(default=None, ge=0)
    # Set when the wrapped agent raised an exception that was not handled.
    error: str | None = None
    expected_span_count: int | None = Field(default=None, ge=0)
    _index: _TrajectoryIndex | None = PrivateAttr(default=None)

    def _enable_index(self) -> None:
        if self._index is None:
            idx = _TrajectoryIndex()
            for span in self.spans:
                idx.append(span)
            self._index = idx

    def _index_append(self, span: Span) -> None:
        if self._index is not None:
            self._index.append(span)

    def _index_update(self, span: Span) -> None:
        if self._index is not None:
            self._index.update(span)

    def _incremental_ready(self) -> bool:
        idx = self._index
        return idx is not None and idx.valid and idx.indexed_count == len(self.spans)

    # ---- ordering and selection -------------------------------------------------

    def ordered_spans(self) -> list[Span]:
        """Spans by start time. Ties keep insertion order."""
        return sorted(self.spans, key=lambda s: s.start_ns)

    def agent_spans(self) -> list[Span]:
        return [s for s in self.ordered_spans() if s.kind is SpanKind.AGENT]

    def tool_spans(self) -> list[Span]:
        return [s for s in self.ordered_spans() if s.kind is SpanKind.TOOL]

    def agent_sequence(self) -> list[str]:
        """Agent visit order with consecutive repeats collapsed.

        ``[triage, triage, ledger, triage]`` becomes ``[triage, ledger, triage]``.
        """
        sequence: list[str] = []
        for span in self.agent_spans():
            agent = span.agent_name or span.name
            if not sequence or sequence[-1] != agent:
                sequence.append(agent)
        return sequence

    def handoffs(self) -> list[tuple[str, str]]:
        """Directed agent to agent edges in the order they were taken."""
        sequence = self.agent_sequence()
        return list(zip(sequence, sequence[1:], strict=False))

    # ---- aggregates -------------------------------------------------------------

    def token_attribution(self) -> list[tuple[Span, int, int]]:
        """Token usage per span as ``(span, input_tokens, output_tokens)``, deduplicated.

        Frameworks often report usage on a model span and again, rolled up, on
        the enclosing agent span. Summing both doubles budgets and costs, so
        usage is attributed like this:

        * a span with no token reporting descendants keeps its own usage,
        * a span whose input and output usage are both at least the sum of its
          descendants is read as a roll up: the descendants keep theirs and
          the span keeps only the remainder (zero for an exact roll up),
        * a span that is smaller than its descendants on either side cannot be
          a roll up, so it is counted in full on top of them.

        If the span graph is not a valid DAG every span is counted in full,
        which can only over count (fail closed for budgets).
        """
        by_id = {s.span_id: s for s in self.spans}
        full = [(s, s.input_tokens, s.output_tokens) for s in self.spans if s.total_tokens]
        if len(by_id) != len(self.spans):
            return full
        children: dict[str, list[Span]] = {}
        roots: list[Span] = []
        for span in self.spans:
            if span.parent_id is not None and span.parent_id in by_id:
                children.setdefault(span.parent_id, []).append(span)
            else:
                roots.append(span)

        rows: list[tuple[Span, int, int]] = []
        visited: set[str] = set()

        def visit(span: Span) -> tuple[int, int]:
            visited.add(span.span_id)
            below_in = below_out = 0
            for child in children.get(span.span_id, ()):
                child_in, child_out = visit(child)
                below_in += child_in
                below_out += child_out
            own_in, own_out = span.input_tokens, span.output_tokens
            if (below_in or below_out) and own_in >= below_in and own_out >= below_out:
                own_in -= below_in
                own_out -= below_out
            if own_in or own_out:
                rows.append((span, own_in, own_out))
            return below_in + own_in, below_out + own_out

        for root in roots:
            visit(root)
        if len(visited) != len(self.spans):  # a parent cycle left spans unreachable
            return full
        return rows

    @property
    def total_input_tokens(self) -> int:
        if self._incremental_ready():
            idx = self._index
            assert idx is not None
            if not idx.tokens_dirty:
                return idx.total_input_tokens
        return sum(row[1] for row in self.token_attribution())

    @property
    def total_output_tokens(self) -> int:
        if self._incremental_ready():
            idx = self._index
            assert idx is not None
            if not idx.tokens_dirty:
                return idx.total_output_tokens
        return sum(row[2] for row in self.token_attribution())

    @property
    def total_tokens(self) -> int:
        if self._incremental_ready():
            idx = self._index
            assert idx is not None
            if not idx.tokens_dirty:
                return idx.total_input_tokens + idx.total_output_tokens
        return sum(row[1] + row[2] for row in self.token_attribution())

    @property
    def latency_ms(self) -> float:
        if self._incremental_ready():
            idx = self._index
            assert idx is not None
            start = self.start_ns or (idx.min_start_ns if idx.min_start_ns is not None else 0)
            end = self.end_ns if self.end_ns is not None else (
                idx.max_end_ns if idx.indexed_count else start
            )
            return max(0.0, (end - start) / 1e6)
        starts = [s.start_ns for s in self.spans]
        ends = [s.end_ns if s.end_ns is not None else s.start_ns for s in self.spans]
        start = self.start_ns or (min(starts) if starts else 0)
        end = self.end_ns if self.end_ns is not None else (max(ends) if ends else start)
        return max(0.0, (end - start) / 1e6)

    def metrics(self) -> dict[str, float]:
        if self._incremental_ready():
            idx = self._index
            assert idx is not None
            if not idx.tokens_dirty:
                input_tokens = idx.total_input_tokens
                output_tokens = idx.total_output_tokens
            else:
                usage = self.token_attribution()
                input_tokens = sum(row[1] for row in usage)
                output_tokens = sum(row[2] for row in usage)
            return {
                "latency_ms": round(self.latency_ms, 3),
                "input_tokens": float(input_tokens),
                "output_tokens": float(output_tokens),
                "total_tokens": float(input_tokens + output_tokens),
                "span_count": float(len(self.spans)),
                "hops": float(idx.handoff_count),
                "tool_calls": float(idx.tool_count),
                "tool_errors": float(len(idx.error_tool_ids)),
            }
        tools = self.tool_spans()
        usage = self.token_attribution()
        input_tokens = sum(row[1] for row in usage)
        output_tokens = sum(row[2] for row in usage)
        return {
            "latency_ms": round(self.latency_ms, 3),
            "input_tokens": float(input_tokens),
            "output_tokens": float(output_tokens),
            "total_tokens": float(input_tokens + output_tokens),
            "span_count": float(len(self.spans)),
            "hops": float(len(self.handoffs())),
            "tool_calls": float(len(tools)),
            "tool_errors": float(sum(1 for s in tools if s.status is SpanStatus.ERROR)),
        }

    # ---- DAG structure ----------------------------------------------------------

    def dag_errors(self) -> list[str]:
        """Structural problems in the span parent graph. Empty means a valid DAG."""
        errors: list[str] = []
        seen: set[str] = set()
        for span in self.spans:
            if span.span_id in seen:
                errors.append(f"duplicate span_id {span.span_id}")
            seen.add(span.span_id)
        parents = {s.span_id: s.parent_id for s in self.spans}
        for span_id, parent_id in parents.items():
            if parent_id is not None and parent_id not in parents:
                errors.append(f"span {span_id} has unknown parent {parent_id}")
        for span_id in parents:
            path = {span_id}
            cursor = parents.get(span_id)
            while cursor is not None and cursor in parents:
                if cursor in path:
                    errors.append(f"parent cycle through span {span_id}")
                    break
                path.add(cursor)
                cursor = parents.get(cursor)
        return errors

    def topological_spans(self) -> list[Span]:
        """Spans with every parent before its children. Raises on an invalid DAG."""
        problems = self.dag_errors()
        if problems:
            raise ValueError("invalid span DAG: " + "; ".join(problems))
        by_id = {s.span_id: s for s in self.spans}
        emitted: set[str] = set()
        result: list[Span] = []

        def visit(span: Span) -> None:
            if span.span_id in emitted:
                return
            if span.parent_id is not None:
                visit(by_id[span.parent_id])
            emitted.add(span.span_id)
            result.append(span)

        for span in self.ordered_spans():
            visit(span)
        return result


class AssertionResult(BaseModel):
    """Outcome of one invariant on one trajectory."""

    model_config = ConfigDict(extra="forbid")

    invariant: str
    passed: bool
    inconclusive: bool = False
    severity: Severity = Severity.BLOCK
    stage: Stage = Stage.OUTPUT
    message: str = ""
    # Evidence is exported to telemetry. Invariants must mask sensitive values.
    evidence: list[str] = Field(default_factory=list)
    span_ids: list[str] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_inconclusive(self) -> AssertionResult:
        if self.inconclusive and self.passed:
            raise ValueError("inconclusive=True requires passed=False")
        return self


class InvariantPolicy(BaseModel):
    """One invariant and its sanitized settings in a policy snapshot."""

    model_config = ConfigDict(extra="forbid")

    name: str
    severity: Severity = Severity.BLOCK
    settings: dict[str, Any] = Field(default_factory=dict)


class PolicySummary(BaseModel):
    """Ordered list of invariants that judged a run and its canonical SHA-256 hash."""

    model_config = ConfigDict(extra="forbid")

    invariants: list[InvariantPolicy] = Field(default_factory=list)
    policy_hash: str


class EvalReport(BaseModel):
    """Verdict for one execution."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.1"
    trace_id: str
    name: str = "agent"
    model: str | None = None
    stage: Stage = Stage.OUTPUT
    passed: bool
    blocked_at: Stage | None = None
    results: list[AssertionResult] = Field(default_factory=list)
    metrics: dict[str, float] = Field(default_factory=dict)
    policy: PolicySummary | None = None

    @property
    def violations(self) -> list[AssertionResult]:
        return [r for r in self.results if not r.passed]

    @property
    def violated_names(self) -> list[str]:
        return [r.invariant for r in self.violations]

    @property
    def verdict(self) -> Literal["pass", "block", "inconclusive"]:
        blocking_failures = [
            r for r in self.results if not r.passed and r.severity is Severity.BLOCK
        ]
        if any(not r.inconclusive for r in blocking_failures):
            return "block"
        if any(r.inconclusive for r in blocking_failures):
            return "inconclusive"
        if not self.passed:
            return "block"
        return "pass"

    def summary(self) -> str:
        head = f"[{self.name}] verdict={self.verdict}"
        if self.blocked_at is not None:
            head += f" blocked_at={self.blocked_at.value}"
        lines = [head]
        for result in self.results:
            if result.passed:
                mark = "PASS"
            elif result.inconclusive:
                mark = "INCONCLUSIVE"
            else:
                mark = "FAIL"
            line = f"  {mark} {result.invariant}"
            if result.message:
                line += f": {result.message}"
            lines.append(line)
            for item in result.evidence:
                lines.append(f"       evidence: {item}")
        return "\n".join(lines)
