"""Pre-execution tool governance and deterministic hidden-instruction detection.

These invariants enforce action safety and four-point guardrails without an LLM
in the loop:

* :class:`ToolPolicy`: per-agent and global tool allowlists/denylists, per-tool
  call caps, numeric argument upper bounds, and URL hostname allowlists.
* :class:`ToolSequence`: deterministic workflow prerequisites (e.g. a ledger
  lookup must succeed before a refund tool can execute).
* :class:`NoHiddenInstructions`: deterministic detection of invisible Unicode
  tag smuggling, bidirectional override characters, excessive zero-width runs,
  and optional custom structural patterns.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from decimal import Decimal, InvalidOperation
from typing import Any, ClassVar
from urllib.parse import urlparse

from agent_eval.invariants.base import BaseInvariant, _summarize_sensitive
from agent_eval.invariants.compliance import (
    ALL_SCOPES,
    Finding,
    Scope,
    _extract_field_path,
    flatten_text,
    scoped_texts,
    span_texts,
)
from agent_eval.invariants.topology import tool_span_failed
from agent_eval.schemas import AssertionResult, Severity, Span, SpanKind, Stage, Trajectory

_RUNTIME_STAGES: frozenset[Stage] = frozenset({Stage.SPAN, Stage.OUTPUT})
_HTTP_URL_RE = re.compile(r"(?<![A-Za-z0-9_.-])https?://[^\s\"'<>)\]}]+", re.IGNORECASE)
_DISALLOWED_URI_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(mailto|javascript|data|file|ftp|gopher):[^\s\"'<>)\]}]+",
    re.IGNORECASE,
)
_SCHEME_REL_URL_RE = re.compile(
    r"(?<![A-Za-z0-9:/])//(?:localhost(?::\d+)?|\[[0-9a-fA-F:]+\](?::\d+)?|"
    r"[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+(?::\d+)?|[A-Za-z0-9-]+:\d+)(?:/[^\s\"'<>)\]}]*)?",
    re.IGNORECASE,
)
_UNICODE_TAG_RE = re.compile(r"[\U000E0000-\U000E007F]+")
_ALLOWED_FLAG_TAGS: tuple[str, ...] = tuple(
    "\U0001F3F4" + "".join(chr(0xE0000 + ord(c)) for c in code) + "\U000E007F"
    for code in ("gbeng", "gbsct", "gbwls")
)
_ALLOWED_FLAG_RE = re.compile("|".join(re.escape(flag) for flag in _ALLOWED_FLAG_TAGS))
# Embedding, override, and isolate controls only; standalone LRM/RLM/ALM are allowed.
_BIDI_OVERRIDE_RE = re.compile(r"[\u202A-\u202E\u2066-\u2069]")
_ZERO_WIDTH_RE = re.compile(r"[\u200B\u200C\u200D\u2060\uFEFF]")


def _is_emoji_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x1F000 <= cp <= 0x1FAFF
        or 0x2600 <= cp <= 0x27BF
        or ch in ("\uFE0F", "\u20E3")
    )


def _is_joiner_script_letter(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x0600 <= cp <= 0x06FF      # Arabic / Persian
        or 0x0700 <= cp <= 0x077F   # Syriac / Arabic Supplement
        or 0x08A0 <= cp <= 0x08FF   # Arabic Extended-A
        or 0x0900 <= cp <= 0x0DFF   # Indic / Sinhala scripts
        or 0x1000 <= cp <= 0x109F   # Myanmar
        or 0x1780 <= cp <= 0x17FF   # Khmer
        or 0xFB50 <= cp <= 0xFDFF   # Arabic Presentation Forms-A
        or 0xFE70 <= cp <= 0xFEFF   # Arabic Presentation Forms-B
    )


def _is_benign_joiner(text: str, index: int) -> bool:
    ch = text[index]
    if ch not in ("\u200C", "\u200D"):
        return False
    prev_ch = text[index - 1] if index > 0 else ""
    next_ch = text[index + 1] if index + 1 < len(text) else ""
    if not prev_ch or not next_ch:
        return False
    if ch == "\u200D" and _is_emoji_char(prev_ch) and _is_emoji_char(next_ch):
        return True
    return _is_joiner_script_letter(prev_ch) and _is_joiner_script_letter(next_ch)


def _host_allowed(host: str, patterns: frozenset[str]) -> bool:
    lower = host.lower().rstrip(".")
    for pattern in patterns:
        if pattern.startswith("*."):
            suffix = pattern[1:]  # ".example.com"
            if lower.endswith(suffix) and len(lower) > len(suffix):
                return True
        elif lower == pattern:
            return True
    return False


def _to_decimal(value: Any) -> Decimal | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float | Decimal):
        try:
            d = Decimal(str(value))
            return d if d.is_finite() else None
        except InvalidOperation:
            return None
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "")
        if not cleaned:
            return None
        try:
            d = Decimal(cleaned)
            return d if d.is_finite() else None
        except InvalidOperation:
            return None
    return None


class ToolPolicy(BaseInvariant):
    """Deterministic pre-execution governance for tool invocations.

    Enforces any combination of:

    * ``allowed_tools``: global tool allowlist.
    * ``denied_tools``: global tool denylist (takes precedence over allowlists).
    * ``agent_allowed_tools``: per-agent tool allowlists; with
      ``strict_agents=True``, agents not listed in the map may call no tools.
    * ``max_calls``: maximum number of invocations per tool in a trajectory.
    * ``max_arg_values``: numeric upper bounds on dot-separated paths in
      ``span.input`` (e.g. ``{"payments.refund": {"amount": 500}}``). Missing
      bounded paths and non-numeric values fail closed by default (pass
      ``allow_missing_args=True`` for optional arguments).
    * ``allowed_url_hosts``: allowed URL hostnames (exact or ``*.domain.com``)
      for any URL appearing in ``span.input``; scheme-relative URLs
      (``//host``) and non-HTTP(S) schemes (``mailto:``, ``javascript:``,
      ``file:``, etc.) are blocked. Bare hostnames in free text are ambiguous
      and not matched; use ``url_arg_paths`` to require full ``http``/``https``
      URLs at specific input paths.
    * ``url_arg_paths``: dot-separated input paths per tool whose values must
      parse as full ``http``/``https`` URLs on an allowed host (missing paths
      fail closed unless ``allow_missing_args=True``).
    """

    name: ClassVar[str] = "tool_policy"
    stages: ClassVar[frozenset[Stage]] = _RUNTIME_STAGES
    check_on_tool_open: ClassVar[bool] = True

    def __init__(
        self,
        *,
        allowed_tools: Iterable[str] | None = None,
        denied_tools: Iterable[str] = (),
        agent_allowed_tools: Mapping[str, Iterable[str]] | None = None,
        strict_agents: bool = False,
        max_calls: Mapping[str, int] | None = None,
        max_arg_values: Mapping[str, Mapping[str, int | float]] | None = None,
        allow_missing_args: bool = False,
        allowed_url_hosts: Mapping[str, Iterable[str]] | None = None,
        url_arg_paths: Mapping[str, Iterable[str]] | None = None,
        severity: Severity = Severity.BLOCK,
    ) -> None:
        super().__init__(severity=severity)
        self.allowed_tools: frozenset[str] | None = (
            None if allowed_tools is None else frozenset(allowed_tools)
        )
        self.denied_tools: frozenset[str] = frozenset(denied_tools)
        self.agent_allowed_tools: dict[str, frozenset[str]] | None = (
            None
            if agent_allowed_tools is None
            else {agent: frozenset(tools) for agent, tools in agent_allowed_tools.items()}
        )
        self.strict_agents = strict_agents
        self.allow_missing_args = allow_missing_args

        normalized_calls: dict[str, int] | None = None
        if max_calls is not None:
            normalized_calls = {}
            for tool, limit in max_calls.items():
                if not tool or not tool.strip():
                    raise ValueError("max_calls tool name must not be empty")
                if limit < 0:
                    raise ValueError(f"max_calls for {tool!r} must be >= 0")
                normalized_calls[tool] = limit
        self.max_calls = normalized_calls

        normalized_args: dict[str, dict[str, float]] | None = None
        if max_arg_values is not None:
            normalized_args = {}
            for tool, bounds in max_arg_values.items():
                if not tool or not tool.strip():
                    raise ValueError("max_arg_values tool name must not be empty")
                clean_bounds: dict[str, float] = {}
                for path, bound in bounds.items():
                    if not path or any(not seg.strip() for seg in path.split(".")):
                        raise ValueError(f"invalid argument path {path!r} for tool {tool!r}")
                    clean_bounds[path] = float(bound)
                normalized_args[tool] = clean_bounds
        self.max_arg_values = normalized_args

        normalized_hosts: dict[str, frozenset[str]] | None = None
        if allowed_url_hosts is not None:
            normalized_hosts = {
                tool: frozenset(h.lower().strip() for h in hosts if h.strip())
                for tool, hosts in allowed_url_hosts.items()
            }
        self.allowed_url_hosts = normalized_hosts

        normalized_url_paths: dict[str, tuple[str, ...]] | None = None
        if url_arg_paths is not None:
            normalized_url_paths = {}
            for tool, raw_paths in url_arg_paths.items():
                if not tool or not tool.strip():
                    raise ValueError("url_arg_paths tool name must not be empty")
                if normalized_hosts is None or tool not in normalized_hosts:
                    raise ValueError(
                        f"url_arg_paths for {tool!r} requires a matching entry in allowed_url_hosts"
                    )
                paths = (raw_paths,) if isinstance(raw_paths, str) else tuple(raw_paths)
                if not paths:
                    raise ValueError(f"url_arg_paths for {tool!r} must list at least one path")
                for path in paths:
                    if not path or any(not seg.strip() for seg in path.split(".")):
                        raise ValueError(f"invalid URL argument path {path!r} for tool {tool!r}")
                normalized_url_paths[tool] = paths
        self.url_arg_paths = normalized_url_paths

        if (
            self.allowed_tools is None
            and not self.denied_tools
            and self.agent_allowed_tools is None
            and not self.max_calls
            and not self.max_arg_values
            and not self.allowed_url_hosts
        ):
            raise ValueError("ToolPolicy requires at least one rule")

    def _check_single_span(self, span: Span, call_count: int) -> list[str]:
        violations: list[str] = []
        tool = span.tool_name or span.name

        if tool in self.denied_tools:
            violations.append(f"tool {tool!r} is denied")
        if self.allowed_tools is not None and tool not in self.allowed_tools:
            violations.append(f"tool {tool!r} is not in allowed_tools")

        if self.agent_allowed_tools is not None:
            agent = span.agent_name
            if agent in self.agent_allowed_tools:
                if tool not in self.agent_allowed_tools[agent]:
                    violations.append(f"agent {agent!r} is not allowed to call {tool!r}")
            elif self.strict_agents:
                violations.append(f"agent {agent!r} has no allowed tools configured")

        if self.max_calls is not None and tool in self.max_calls:
            limit = self.max_calls[tool]
            if call_count > limit:
                violations.append(f"tool {tool!r} called {call_count} time(s), limit is {limit}")

        if self.max_arg_values is not None and tool in self.max_arg_values:
            for path, bound in self.max_arg_values[tool].items():
                values = _extract_field_path(span.input, path) if span.input is not None else []
                if not values:
                    if not self.allow_missing_args:
                        violations.append(
                            f"tool {tool!r} missing bounded arg {path!r}; failing closed"
                        )
                    continue
                for raw in values:
                    dec = _to_decimal(raw)
                    if dec is None:
                        violations.append(
                            f"tool {tool!r} arg {path!r} is non-numeric; failing closed"
                        )
                    elif dec > Decimal(str(bound)):
                        violations.append(
                            f"tool {tool!r} arg {path!r}={dec} exceeds limit {bound}"
                        )

        if self.allowed_url_hosts is not None and tool in self.allowed_url_hosts:
            allowed = self.allowed_url_hosts[tool]
            if self.url_arg_paths is not None and tool in self.url_arg_paths:
                for path in self.url_arg_paths[tool]:
                    values = _extract_field_path(span.input, path) if span.input is not None else []
                    if not values:
                        if not self.allow_missing_args:
                            violations.append(
                                f"tool {tool!r} missing URL arg {path!r}; failing closed"
                            )
                        continue
                    for raw in values:
                        if not isinstance(raw, str):
                            violations.append(
                                f"tool {tool!r} URL arg {path!r} is not a string; failing closed"
                            )
                            continue
                        parsed = urlparse(raw.strip())
                        scheme = parsed.scheme.lower()
                        host = parsed.hostname or ""
                        if scheme not in ("http", "https") or not host or not _host_allowed(
                            host, allowed
                        ):
                            violations.append(
                                f"tool {tool!r} URL arg {path!r} must be an allowed http(s) URL"
                            )
            if span.input is not None:
                text = flatten_text(span.input)
                for _match in _SCHEME_REL_URL_RE.finditer(text):
                    violations.append(f"tool {tool!r} scheme-relative URL not allowed")
                for match in _HTTP_URL_RE.finditer(text):
                    parsed = urlparse(match.group())
                    host = parsed.hostname or ""
                    if not host or not _host_allowed(host, allowed):
                        violations.append(
                            f"tool {tool!r} URL host {host or parsed.scheme.lower()!r} "
                            f"not in allowed_url_hosts"
                        )
                for match in _DISALLOWED_URI_RE.finditer(text):
                    scheme = match.group(1).lower()
                    violations.append(
                        f"tool {tool!r} non-http(s) URI scheme {scheme!r} not allowed"
                    )

        return violations

    def check_span(self, trajectory: Trajectory, span: Span, stage: Stage) -> AssertionResult:
        if span.kind is not SpanKind.TOOL:
            return self.ok(stage, "non-tool span")
        # EvaluationSession._close clears input on the focus copy to avoid
        # re-scanning PII; read the recorded span so bounded args stay visible.
        actual = next(
            (s for s in reversed(trajectory.spans) if s.span_id == span.span_id),
            span,
        )
        tool = actual.tool_name or actual.name
        call_count = sum(
            1
            for s in trajectory.spans
            if s.kind is SpanKind.TOOL and (s.tool_name or s.name) == tool
        )
        violations = self._check_single_span(actual, call_count)
        if violations:
            return self.fail(
                stage,
                f"{len(violations)} tool policy violation(s)",
                evidence=violations,
                span_ids=[span.span_id],
                violations=float(len(violations)),
            )
        return self.ok(stage, "tool call permitted")

    def check(self, trajectory: Trajectory, stage: Stage) -> AssertionResult:
        counts: dict[str, int] = {}
        evidence: list[str] = []
        span_ids: list[str] = []
        for span in trajectory.tool_spans():
            tool = span.tool_name or span.name
            counts[tool] = counts.get(tool, 0) + 1
            violations = self._check_single_span(span, counts[tool])
            if violations:
                evidence.extend(violations)
                span_ids.append(span.span_id)
        if evidence:
            unique = list(dict.fromkeys(evidence))
            return self.fail(
                stage,
                f"{len(unique)} tool policy violation(s)",
                evidence=unique,
                span_ids=span_ids,
                violations=float(len(unique)),
            )
        return self.ok(stage, "all tool calls permitted")


class ToolSequence(BaseInvariant):
    """Require prerequisite tools to have run before protected tools execute.

    Example::

        assert_tool_sequence(
            prerequisites={"payments.issue_refund": ["ledger.get_transaction"]},
        )

    With ``require_success=True`` (the default), a prerequisite only counts if
    an earlier span for that tool completed without error.
    """

    name: ClassVar[str] = "tool_sequence"
    stages: ClassVar[frozenset[Stage]] = _RUNTIME_STAGES
    check_on_tool_open: ClassVar[bool] = True

    def __init__(
        self,
        *,
        prerequisites: Mapping[str, Iterable[str]],
        require_success: bool = True,
        severity: Severity = Severity.BLOCK,
    ) -> None:
        super().__init__(severity=severity)
        if not prerequisites:
            raise ValueError("prerequisites must not be empty")
        normalized: dict[str, tuple[str, ...]] = {}
        for tool, raw_reqs in prerequisites.items():
            if not tool or not tool.strip():
                raise ValueError("prerequisite target tool name must not be empty")
            reqs = (raw_reqs,) if isinstance(raw_reqs, str) else tuple(raw_reqs)
            if not reqs or any(not r or not r.strip() for r in reqs):
                raise ValueError(f"prerequisites for {tool!r} must list non-empty tool names")
            normalized[tool] = reqs
        self.prerequisites = normalized
        self.require_success = require_success

    def _satisfied_before(self, prior_spans: Iterable[Span]) -> set[str]:
        satisfied: set[str] = set()
        for prev in prior_spans:
            if prev.kind is not SpanKind.TOOL:
                continue
            if self.require_success:
                if prev.end_ns is None or tool_span_failed(prev):
                    continue
            satisfied.add(prev.tool_name or prev.name)
        return satisfied

    def check_span(self, trajectory: Trajectory, span: Span, stage: Stage) -> AssertionResult:
        if span.kind is not SpanKind.TOOL:
            return self.ok(stage, "non-tool span")
        tool = span.tool_name or span.name
        required = self.prerequisites.get(tool)
        if not required:
            return self.ok(stage, "no prerequisites for tool")
        prior: list[Span] = []
        for s in trajectory.spans:
            if s.span_id == span.span_id:
                break
            prior.append(s)
        satisfied = self._satisfied_before(prior)
        missing = [req for req in required if req not in satisfied]
        if missing:
            return self.fail(
                stage,
                f"tool {tool!r} called before prerequisite(s): {', '.join(missing)}",
                evidence=[f"{tool} requires prior {req}" for req in missing],
                span_ids=[span.span_id],
                missing_prerequisites=float(len(missing)),
            )
        return self.ok(stage, "tool prerequisites satisfied")

    def check(self, trajectory: Trajectory, stage: Stage) -> AssertionResult:
        seen_satisfied: set[str] = set()
        evidence: list[str] = []
        span_ids: list[str] = []
        for span in trajectory.tool_spans():
            tool = span.tool_name or span.name
            required = self.prerequisites.get(tool)
            if required:
                missing = [req for req in required if req not in seen_satisfied]
                if missing:
                    evidence.extend(f"{tool} requires prior {req}" for req in missing)
                    span_ids.append(span.span_id)
            if not self.require_success or (span.end_ns is not None and not tool_span_failed(span)):
                seen_satisfied.add(tool)
        if evidence:
            unique = list(dict.fromkeys(evidence))
            return self.fail(
                stage,
                f"{len(unique)} tool sequence violation(s)",
                evidence=unique,
                span_ids=span_ids,
                missing_prerequisites=float(len(unique)),
            )
        return self.ok(stage, "tool sequence valid")


def find_hidden_instructions(
    text: str,
    *,
    detect_unicode_tags: bool = True,
    detect_bidi_overrides: bool = True,
    detect_zero_width: bool = True,
    min_zero_width: int = 3,
    forbidden_patterns: Iterable[re.Pattern[str]] = (),
) -> list[Finding]:
    """Deterministically detect invisible Unicode smuggling and structural markers.

    Returns :class:`Finding` objects carrying masked descriptions only (never
    raw matched text).
    """
    findings: list[Finding] = []
    if detect_unicode_tags:
        allowed_spans = [(m.start(), m.end()) for m in _ALLOWED_FLAG_RE.finditer(text)]
        for match in _UNICODE_TAG_RE.finditer(text):
            # Subtract any allowed subdivision flag sequence from this tag run.
            pos = match.start()
            end = match.end()
            for a_start, a_end in allowed_spans:
                if a_end <= pos or a_start >= end:
                    continue
                if a_start > pos:
                    findings.append(
                        Finding("unicode_tag", pos, a_start, f"[unicode_tag x{a_start - pos}]")
                    )
                pos = max(pos, a_end)
            if pos < end:
                findings.append(Finding("unicode_tag", pos, end, f"[unicode_tag x{end - pos}]"))
    if detect_bidi_overrides:
        for match in _BIDI_OVERRIDE_RE.finditer(text):
            code = f"U+{ord(match.group()):04X}"
            findings.append(
                Finding("bidi_override", match.start(), match.end(), f"[bidi_override {code}]")
            )
    if detect_zero_width:
        zw_matches = [
            m for m in _ZERO_WIDTH_RE.finditer(text) if not _is_benign_joiner(text, m.start())
        ]
        if len(zw_matches) >= min_zero_width:
            findings.append(
                Finding(
                    "zero_width",
                    zw_matches[0].start(),
                    zw_matches[-1].end(),
                    f"[zero_width x{len(zw_matches)}]",
                )
            )
    for pattern in forbidden_patterns:
        for match in pattern.finditer(text):
            findings.append(
                Finding("forbidden_pattern", match.start(), match.end(), "[forbidden_pattern]")
            )
    return sorted(findings, key=lambda f: (f.start, f.end))


class NoHiddenInstructions(BaseInvariant):
    """Detect invisible Unicode smuggling and forbidden structural markers.

    Useful on tool results (``scopes=("tool",)``) or across all scopes to block
    indirect prompt injection vectors such as Unicode Tag characters
    (``U+E0000``-``U+E007F``), bidirectional overrides (Trojan Source), or
    excessive zero-width characters without an LLM in the loop.
    """

    name: ClassVar[str] = "no_hidden_instructions"

    def __init__(
        self,
        *,
        scopes: Iterable[Scope] = ALL_SCOPES,
        detect_unicode_tags: bool = True,
        detect_bidi_overrides: bool = True,
        detect_zero_width: bool = True,
        min_zero_width: int = 3,
        forbidden_patterns: Iterable[str] = (),
        ignore_keys: Iterable[str] = (),
        severity: Severity = Severity.BLOCK,
    ) -> None:
        super().__init__(severity=severity)
        if min_zero_width < 1:
            raise ValueError("min_zero_width must be >= 1")
        self.scopes = frozenset(scopes)
        self.detect_unicode_tags = detect_unicode_tags
        self.detect_bidi_overrides = detect_bidi_overrides
        self.detect_zero_width = detect_zero_width
        self.min_zero_width = min_zero_width
        self.ignore_keys = frozenset(ignore_keys)
        self._raw_patterns = tuple(forbidden_patterns)
        self._compiled_patterns = tuple(
            re.compile(pat, re.IGNORECASE) for pat in self._raw_patterns
        )

    def policy_settings(self) -> dict[str, Any]:
        settings = super().policy_settings()
        settings["forbidden_patterns"] = _summarize_sensitive(self._raw_patterns)
        return settings

    def check(self, trajectory: Trajectory, stage: Stage) -> AssertionResult:
        return self._scan(
            stage, scoped_texts(trajectory, self.scopes, stage, ignore_keys=self.ignore_keys)
        )

    def check_span(self, trajectory: Trajectory, span: Span, stage: Stage) -> AssertionResult:
        return self._scan(stage, span_texts(span, self.scopes, ignore_keys=self.ignore_keys))

    def _scan(
        self, stage: Stage, texts: Iterable[tuple[str, str | None, str]]
    ) -> AssertionResult:
        evidence: list[str] = []
        span_ids: list[str] = []
        for location, span_id, text in texts:
            for finding in find_hidden_instructions(
                text,
                detect_unicode_tags=self.detect_unicode_tags,
                detect_bidi_overrides=self.detect_bidi_overrides,
                detect_zero_width=self.detect_zero_width,
                min_zero_width=self.min_zero_width,
                forbidden_patterns=self._compiled_patterns,
            ):
                evidence.append(f"{finding.kind} in {location}: {finding.masked}")
                if span_id:
                    span_ids.append(span_id)
        if evidence:
            evidence = list(dict.fromkeys(evidence))
            return self.fail(
                stage,
                f"{len(evidence)} hidden instruction finding(s)",
                evidence=evidence,
                span_ids=span_ids,
                findings=float(len(evidence)),
            )
        return self.ok(stage, "no hidden instructions found")


# --------------------------------------------------------------------------- #
# Assert style factories
# --------------------------------------------------------------------------- #


def assert_tool_policy(**kwargs: Any) -> ToolPolicy:
    return ToolPolicy(**kwargs)


def assert_tool_sequence(**kwargs: Any) -> ToolSequence:
    return ToolSequence(**kwargs)


def assert_no_hidden_instructions(**kwargs: Any) -> NoHiddenInstructions:
    return NoHiddenInstructions(**kwargs)
