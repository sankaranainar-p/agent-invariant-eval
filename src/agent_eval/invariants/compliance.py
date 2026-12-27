"""Compliance invariants: PII, PCI (Luhn) and numeric grounding.

Everything here is deterministic: regular expressions, checksums, Shannon
entropy and exact decimal comparison. No model calls.

Evidence attached to results is always masked, because results are exported
to telemetry backends.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any, ClassVar, Literal, Protocol, runtime_checkable

from pydantic import BaseModel

from agent_eval.invariants.base import BaseInvariant
from agent_eval.schemas import (
    AssertionResult,
    Severity,
    Span,
    SpanKind,
    SpanStatus,
    Stage,
    Trajectory,
)

Scope = Literal["input", "output", "tool", "model"]
ALL_SCOPES: frozenset[Scope] = frozenset({"input", "output", "tool", "model"})


# --------------------------------------------------------------------------- #
# Payload flattening
# --------------------------------------------------------------------------- #

def flatten_text(payload: Any, *, ignore_keys: Iterable[str] = ()) -> str:
    """Flatten any payload (str, dict, list, pydantic model, scalar) to text.

    Dictionary keys are included, so a value such as ``{"cvv": 123}`` keeps the
    keyword next to the number. Keys in ``ignore_keys`` are skipped along with
    their values.
    """
    parts: list[str] = []
    seen: set[int] = set()
    ignored = frozenset(ignore_keys)

    def walk(node: Any) -> None:
        if node is None:
            return
        if isinstance(node, str):
            parts.append(node)
        elif isinstance(node, BaseModel):
            obj_id = id(node)
            if obj_id in seen:
                return
            seen.add(obj_id)
            try:
                walk(node.model_dump())
            finally:
                seen.discard(obj_id)
        elif isinstance(node, Mapping):
            obj_id = id(node)
            if obj_id in seen:
                return
            seen.add(obj_id)
            try:
                for key, value in node.items():
                    if str(key) in ignored:
                        continue
                    if isinstance(value, (str, int, float, Decimal)) and not isinstance(
                        value, bool
                    ):
                        parts.append(f"{key}: {value}")
                    else:
                        parts.append(str(key))
                        walk(value)
            finally:
                seen.discard(obj_id)
        elif isinstance(node, (list, tuple, set, frozenset)):
            obj_id = id(node)
            if obj_id in seen:
                return
            seen.add(obj_id)
            try:
                for item in node:
                    walk(item)
            finally:
                seen.discard(obj_id)
        else:
            parts.append(str(node))

    walk(payload)
    return "\n".join(parts)


def span_texts(
    span: Span, scopes: Iterable[Scope], *, ignore_keys: Iterable[str] = ()
) -> Iterator[tuple[str, str | None, str]]:
    """Yield ``(location, span_id, text)`` for the payloads of one span."""
    scope: Scope = "tool" if span.kind is SpanKind.TOOL else "model"
    if scope not in set(scopes):
        return
    for side, payload in (("input", span.input), ("output", span.output)):
        if payload is not None:
            text = flatten_text(payload, ignore_keys=ignore_keys)
            yield f"{span.name} {side}", span.span_id, text


def scoped_texts(
    trajectory: Trajectory,
    scopes: Iterable[Scope],
    stage: Stage | None = None,
    *,
    ignore_keys: Iterable[str] = (),
) -> Iterator[tuple[str, str | None, str]]:
    """Yield ``(location, span_id, text)`` for every payload inside the scopes.

    At the input stage only the trajectory input is yielded. Otherwise the
    whole trajectory is covered.
    """
    wanted = set(scopes)
    if "input" in wanted and trajectory.input is not None:
        yield "input", None, flatten_text(trajectory.input, ignore_keys=ignore_keys)
    if stage is Stage.INPUT:
        return
    for span in trajectory.ordered_spans():
        yield from span_texts(span, wanted, ignore_keys=ignore_keys)
    if "output" in wanted and trajectory.final_output is not None:
        yield "final output", None, flatten_text(trajectory.final_output, ignore_keys=ignore_keys)


# --------------------------------------------------------------------------- #
# PII
# --------------------------------------------------------------------------- #

@dataclass(frozen=True, slots=True)
class Finding:
    kind: str
    start: int
    end: int
    masked: str


@runtime_checkable
class PiiDetector(Protocol):
    """Protocol for custom deterministic PII detectors."""

    kind: str

    def find(self, text: str) -> Iterable[Finding]:
        """Return findings for ``text``. Each finding must carry masked evidence only."""
        ...


BUILTIN_PII_KINDS: frozenset[str] = frozenset(
    {
        "ssn",
        "routing_number",
        "aadhaar",
        "aadhaar_vid",
        "iban",
        "email",
        "known_secret",
        "high_entropy_secret",
    }
)


_SSN_FORMATTED = re.compile(
    r"(?<!\d)(?!000|666|9\d\d)\d{3}([- ])(?!00)\d{2}\1(?!0000)\d{4}(?!\d)"
)
_NINE_DIGITS = re.compile(r"(?<!\d)\d{9}(?!\d)")
# Letter boundaries instead of \b, so keys such as "routing_number" count.
_SSN_KEYWORDS = r"ssn|social[\s_]+security|tax[\s_]*id|tin"
_ROUTING_KEYWORDS = r"routing|aba|rtn"
_AADHAAR_KEYWORDS = r"aadha?ar|uidai|virtual[\s_]+id|vid"
_SSN_CONTEXT = re.compile(rf"(?<![A-Za-z])(?:{_SSN_KEYWORDS})(?![A-Za-z])", re.IGNORECASE)
_ROUTING_CONTEXT = re.compile(
    rf"(?<![A-Za-z])(?:{_ROUTING_KEYWORDS})(?![A-Za-z])", re.IGNORECASE
)
_AADHAAR_CONTEXT = re.compile(
    rf"(?<![A-Za-z])(?:{_AADHAAR_KEYWORDS})(?![A-Za-z])", re.IGNORECASE
)
_BUILTIN_CONTEXT: dict[str, tuple[str, re.Pattern[str]]] = {
    "ssn": (_SSN_KEYWORDS, _SSN_CONTEXT),
    "routing_number": (_ROUTING_KEYWORDS, _ROUTING_CONTEXT),
    "aadhaar": (_AADHAAR_KEYWORDS, _AADHAAR_CONTEXT),
}
ContextMode = Literal["extend", "replace"]
# "Letter" in any script: a word character that is not a digit or an underscore.
_UNICODE_LETTER = r"[^\W\d_]"
_AADHAAR_CANDIDATE = re.compile(
    r"(?<!\d)(?:"
    r"(?P<vid>\d{16}|\d{4}(?P<vs>[- ])\d{4}(?P=vs)\d{4}(?P=vs)\d{4})"
    r"|(?P<aadhaar>[2-9]\d{11}|[2-9]\d{3}(?P<as>[- ])\d{4}(?P=as)\d{4})"
    r")(?!\d)"
)
_AADHAAR_LINE_SEP = r"(?:[ -]|[ \t]*\r?\n[ \t]*)"
_AADHAAR_CANDIDATE_MULTILINE = re.compile(
    rf"(?<!\d)(?:"
    rf"(?P<vid>\d{{16}}"
    rf"|\d{{4}}{_AADHAAR_LINE_SEP}\d{{4}}{_AADHAAR_LINE_SEP}\d{{4}}{_AADHAAR_LINE_SEP}\d{{4}})"
    rf"|(?P<aadhaar>[2-9]\d{{11}}"
    rf"|[2-9]\d{{3}}{_AADHAAR_LINE_SEP}\d{{4}}{_AADHAAR_LINE_SEP}\d{{4}})"
    rf")(?!\d)"
)
_EMAIL = re.compile(r"(?<![\w.+@-])[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+")
_KNOWN_SECRET = re.compile(
    r"(?<![A-Za-z0-9_-])(?:"
    r"(?:AKIA|ASIA)[0-9A-Z]{16}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}"
    r"|github_pat_[A-Za-z0-9_]{20,}"
    r"|(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,}"
    r"|sk-(?:ant|proj)-[A-Za-z0-9_-]{20,}"
    r"|AIza[0-9A-Za-z_-]{35}"
    r"|xox[baprs]-[A-Za-z0-9-]{10,}"
    r")(?![A-Za-z0-9_-])"
)
_SECRET_TOKEN = re.compile(r"[A-Za-z0-9+/_=-]{24,}")
_HEX_LIKE = re.compile(r"^[0-9a-fA-F-]+$")


def shannon_entropy(text: str) -> float:
    """Shannon entropy in bits per character."""
    if not text:
        return 0.0
    total = len(text)
    return -sum((n / total) * math.log2(n / total) for n in Counter(text).values())


def aba_checksum_valid(digits: str) -> bool:
    """ABA routing number check: prefix range plus the 3-7-1 weighted checksum."""
    if len(digits) != 9 or not digits.isdigit():
        return False
    prefix = int(digits[:2])
    if not (0 <= prefix <= 12 or 21 <= prefix <= 32 or 61 <= prefix <= 72 or prefix == 80):
        return False
    d = [int(c) for c in digits]
    total = 3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5] + d[8])
    return total % 10 == 0 and digits != "000000000"


# Official ISO 13616 IBAN lengths by two-letter country code.
_IBAN_LENGTHS: dict[str, int] = {
    "AD": 24, "AE": 23, "AL": 28, "AT": 20, "AZ": 28, "BA": 20, "BE": 16,
    "BG": 22, "BH": 22, "BI": 27, "BR": 29, "BY": 28, "CH": 21, "CR": 22,
    "CY": 28, "CZ": 24, "DE": 22, "DJ": 27, "DK": 18, "DO": 28, "EE": 20,
    "EG": 29, "ES": 24, "FI": 18, "FK": 18, "FO": 18, "FR": 27, "GB": 22,
    "GE": 22, "GI": 23, "GL": 18, "GR": 27, "GT": 28, "HR": 21, "HU": 28,
    "IE": 22, "IL": 23, "IQ": 23, "IS": 26, "IT": 27, "JO": 30, "KW": 30,
    "KZ": 20, "LB": 28, "LC": 32, "LI": 21, "LT": 20, "LU": 20, "LV": 21,
    "LY": 25, "MC": 27, "MD": 24, "ME": 22, "MK": 19, "MN": 20, "MR": 27,
    "MT": 31, "MU": 30, "NI": 28, "NL": 18, "NO": 15, "OM": 23, "PK": 24,
    "PL": 28, "PS": 29, "PT": 25, "QA": 29, "RO": 24, "RS": 22, "RU": 33,
    "SA": 24, "SC": 31, "SD": 18, "SE": 24, "SI": 19, "SK": 24, "SM": 27,
    "SO": 23, "ST": 25, "SV": 28, "TL": 23, "TN": 24, "TR": 26, "UA": 29,
    "VA": 22, "VG": 24, "XK": 20, "YE": 30,
}
_IBAN_PREFIX = re.compile(r"(?<![A-Za-z0-9])([A-Za-z]{2}\d{2})")


def iban_valid(iban: str) -> bool:
    """ISO 13616 IBAN check: known country length and MOD-97-10 checksum."""
    compact = re.sub(r"[ -]", "", iban).upper()
    if len(compact) < 15 or not compact.isascii():
        return False
    country = compact[:2]
    expected_len = _IBAN_LENGTHS.get(country)
    if expected_len is None or len(compact) != expected_len:
        return False
    if not (compact[2:4].isdigit() and compact[4:].isalnum()):
        return False
    rearranged = compact[4:] + compact[:4]
    expanded = "".join(str(ord(c) - 55) if "A" <= c <= "Z" else c for c in rearranged)
    return int(expanded) % 97 == 1


class IbanDetector:
    """Built-in IBAN detector (ISO 13616 length and MOD-97-10 checksum)."""

    kind: str = "iban"

    def find(self, text: str) -> list[Finding]:
        findings: list[Finding] = []
        n = len(text)
        cursor = 0
        for match in _IBAN_PREFIX.finditer(text):
            start = match.start()
            if start < cursor:
                continue
            country = match.group(1)[:2].upper()
            target_len = _IBAN_LENGTHS.get(country)
            if target_len is None:
                continue
            # Walk forward collecting exactly target_len ASCII alphanumeric chars,
            # allowing single spaces or hyphens between groups.
            pos = match.end()
            collected = 4
            prev_sep = False
            while pos < n and collected < target_len:
                ch = text[pos]
                if ch.isascii() and ch.isalnum():
                    collected += 1
                    prev_sep = False
                    pos += 1
                elif ch in (" ", "-") and not prev_sep:
                    prev_sep = True
                    pos += 1
                else:
                    break
            if collected != target_len:
                continue
            if pos < n and text[pos].isascii() and text[pos].isalnum():
                continue
            raw = text[start:pos]
            if not iban_valid(raw):
                continue
            compact = re.sub(r"[ -]", "", raw).upper()
            masked = f"{compact[:2]}{'*' * (len(compact) - 6)}{compact[-4:]}"
            findings.append(Finding(self.kind, start, pos, masked))
            cursor = pos
        return findings


_IBAN_DETECTOR = IbanDetector()


_VERHOEFF_D: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6),
    (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8),
    (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2),
    (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4),
    (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def verhoeff_valid(number: str) -> bool:
    """Return True when ``number`` (digits only) passes the Verhoeff checksum."""
    if not number or not number.isdigit():
        return False
    checksum = 0
    for index, ch in enumerate(reversed(number)):
        checksum = _VERHOEFF_D[checksum][_VERHOEFF_P[index % 8][int(ch)]]
    return checksum == 0


def _custom_keyword_pattern(keyword: str) -> str:
    words = keyword.split()
    if not words:
        raise ValueError("context keywords must not be empty")
    return r"[\s_]+".join(re.escape(word) for word in words)


def _context_patterns(
    context_keywords: Mapping[str, Iterable[str]] | None, mode: ContextMode
) -> dict[str, re.Pattern[str]]:
    """Return the context pattern for each gated kind, with custom keywords applied.

    Custom keywords match case-insensitively with Unicode letter boundaries, so
    keywords in any script work and ``_`` or digits still count as boundaries.
    """
    if mode not in ("extend", "replace"):
        raise ValueError(f"context_mode must be 'extend' or 'replace', got {mode!r}")
    patterns = {kind: pattern for kind, (_, pattern) in _BUILTIN_CONTEXT.items()}
    if not context_keywords:
        return patterns
    for kind, keywords in context_keywords.items():
        if kind not in _BUILTIN_CONTEXT:
            known = ", ".join(sorted(_BUILTIN_CONTEXT))
            raise ValueError(f"unknown context keyword kind {kind!r}; expected one of {known}")
        if isinstance(keywords, str):
            keywords = (keywords,)
        custom = "|".join(_custom_keyword_pattern(k) for k in keywords)
        alternatives: list[str] = []
        if mode == "extend":
            alternatives.append(rf"(?<![A-Za-z])(?:{_BUILTIN_CONTEXT[kind][0]})(?![A-Za-z])")
        if custom:
            alternatives.append(rf"(?<!{_UNICODE_LETTER})(?:{custom})(?!{_UNICODE_LETTER})")
        # An empty "replace" list disables the keyword for that kind.
        patterns[kind] = re.compile("|".join(alternatives) or r"(?!)", re.IGNORECASE)
    return patterns


def compile_context_pattern(keywords: Iterable[str]) -> re.Pattern[str]:
    """Compile case-insensitive context keywords with Unicode letter boundaries.

    Whitespace inside a keyword also matches ``_``, so ``"member id"`` matches
    both ``"member id"`` and ``"member_id"``. An empty list compiles to a
    pattern that never matches.
    """
    if isinstance(keywords, str):
        keywords = (keywords,)
    custom = "|".join(_custom_keyword_pattern(k) for k in keywords)
    if not custom:
        return re.compile(r"(?!)")
    return re.compile(rf"(?<!{_UNICODE_LETTER})(?:{custom})(?!{_UNICODE_LETTER})", re.IGNORECASE)


def has_context_keyword(
    text: str,
    start: int,
    pattern: re.Pattern[str],
    *,
    window: int = 40,
) -> bool:
    """Return True when ``pattern`` matches within ``window`` characters before ``start``."""
    return pattern.search(text[max(0, start - window) : start]) is not None


def _validate_disabled(disable: Iterable[str]) -> frozenset[str]:
    disabled = frozenset(disable)
    unknown = sorted(disabled - BUILTIN_PII_KINDS)
    if unknown:
        known = ", ".join(sorted(BUILTIN_PII_KINDS))
        raise ValueError(
            f"unknown PII detector kind(s) in disable: {', '.join(unknown)}; "
            f"expected a subset of: {known}"
        )
    return disabled


def _validate_extra_finding(text: str, detector: PiiDetector, finding: Any) -> Finding:
    if not isinstance(finding, Finding):
        raise TypeError(
            f"detector {detector.kind!r} returned {type(finding).__name__}, expected Finding"
        )
    if not (0 <= finding.start < finding.end <= len(text)):
        raise ValueError(
            f"detector {detector.kind!r} returned invalid span [{finding.start}, {finding.end})"
        )
    raw = text[finding.start : finding.end]
    stripped = re.sub(r"[\s-]+", "", raw)
    if raw in finding.masked or (len(stripped) >= 6 and stripped in finding.masked):
        raise ValueError(f"detector {detector.kind!r} returned unmasked evidence; failing closed")
    return finding


def _mask_email(value: str) -> str:
    local, _, domain = value.partition("@")
    return f"{local[:1]}***@{domain}"


def find_pii(
    text: str,
    *,
    detect_secrets: bool = True,
    entropy_threshold: float = 4.0,
    require_routing_context: bool = True,
    require_aadhaar_context: bool = True,
    allow_line_breaks: bool = False,
    allowed_domains: Iterable[str] = (),
    context_keywords: Mapping[str, Iterable[str]] | None = None,
    context_mode: ContextMode = "extend",
    extra_detectors: Iterable[PiiDetector] = (),
    disable: Iterable[str] = (),
) -> list[Finding]:
    """Find SSNs, ABA routing numbers, Aadhaar/VID, emails, secrets and custom PII.

    Bare nine digit routing numbers and 12/16 digit Aadhaar/VID numbers require
    both a valid checksum (ABA 3-7-1 or Verhoeff) and a nearby context keyword
    by default. About one in ten random numbers passes either checksum, so the
    context gate keeps ids and timestamps from being blocked. Set
    ``require_routing_context=False`` or ``require_aadhaar_context=False`` to
    flag on the checksum alone. Set ``allow_line_breaks=True`` to match Aadhaar
    or VID numbers split across a single newline (for PDF or OCR text).

    ``context_keywords`` adds keywords for the context gates, keyed by kind
    (``"ssn"``, ``"routing_number"``, ``"aadhaar"``; the last also covers VID),
    for example ``{"ssn": ["numero de seguro social"]}``. With
    ``context_mode="extend"`` (the default) they are added to the built-in list
    for that kind; with ``"replace"`` they replace it. Custom keywords match
    case-insensitively with Unicode letter boundaries, and whitespace inside a
    keyword also matches ``_``.

    ``extra_detectors`` runs custom :class:`PiiDetector` implementations. Any
    finding whose ``masked`` text still contains the matched raw value is
    rejected with ``ValueError``. ``disable`` turns off one or more built-in
    kinds (unknown kinds raise ``ValueError``).
    """
    findings: list[Finding] = []
    allowed = frozenset(d.lower().lstrip("@") for d in allowed_domains)
    contexts = _context_patterns(context_keywords, context_mode)
    disabled = _validate_disabled(disable)

    if "ssn" not in disabled:
        for match in _SSN_FORMATTED.finditer(text):
            findings.append(
                Finding("ssn", match.start(), match.end(), f"***-**-{match.group()[-4:]}")
            )

    if "ssn" not in disabled or "routing_number" not in disabled:
        for match in _NINE_DIGITS.finditer(text):
            digits = match.group()
            context = text[max(0, match.start() - 40) : match.start()]
            if "ssn" not in disabled and contexts["ssn"].search(context):
                findings.append(
                    Finding("ssn", match.start(), match.end(), f"*****{digits[-4:]}")
                )
            elif (
                "routing_number" not in disabled
                and aba_checksum_valid(digits)
                and (not require_routing_context or contexts["routing_number"].search(context))
            ):
                findings.append(
                    Finding("routing_number", match.start(), match.end(), f"*****{digits[-4:]}")
                )

    if "aadhaar" not in disabled or "aadhaar_vid" not in disabled:
        aadhaar_re = _AADHAAR_CANDIDATE_MULTILINE if allow_line_breaks else _AADHAAR_CANDIDATE
        for match in aadhaar_re.finditer(text):
            raw = match.group()
            digits = re.sub(r"\D", "", raw)
            if len(set(digits)) <= 1 or not verhoeff_valid(digits):
                continue
            context = text[max(0, match.start() - 40) : match.start()]
            if require_aadhaar_context and not contexts["aadhaar"].search(context):
                continue
            if match.group("vid") is not None:
                if "aadhaar_vid" not in disabled:
                    findings.append(
                        Finding(
                            "aadhaar_vid",
                            match.start(),
                            match.end(),
                            f"************{digits[-4:]}",
                        )
                    )
            elif "aadhaar" not in disabled:
                findings.append(
                    Finding("aadhaar", match.start(), match.end(), f"********{digits[-4:]}")
                )

    iban_spans: list[tuple[int, int]] = []
    if "iban" not in disabled:
        for finding in _IBAN_DETECTOR.find(text):
            iban_spans.append((finding.start, finding.end))
            findings.append(finding)

    if "email" not in disabled:
        for match in _EMAIL.finditer(text):
            email = match.group()
            _, _, domain = email.partition("@")
            lower_domain = domain.lower()
            if lower_domain in allowed or any(lower_domain.endswith("." + a) for a in allowed):
                continue
            findings.append(Finding("email", match.start(), match.end(), _mask_email(email)))

    if detect_secrets:
        known_spans: list[tuple[int, int]] = []
        if "known_secret" not in disabled:
            for match in _KNOWN_SECRET.finditer(text):
                token = match.group()
                known_spans.append((match.start(), match.end()))
                findings.append(
                    Finding(
                        "known_secret",
                        match.start(),
                        match.end(),
                        f"{token[:4]}***[{len(token)} chars]",
                    )
                )
        if "high_entropy_secret" not in disabled:
            skip_spans = known_spans + iban_spans
            for match in _SECRET_TOKEN.finditer(text):
                if any(match.start() < end and match.end() > start for start, end in skip_spans):
                    continue
                token = match.group()
                if _HEX_LIKE.match(token):
                    continue  # UUIDs, trace ids, hashes
                if not (any(c.isdigit() for c in token) and any(c.isalpha() for c in token)):
                    continue
                if shannon_entropy(token) >= entropy_threshold:
                    findings.append(
                        Finding(
                            "high_entropy_secret",
                            match.start(),
                            match.end(),
                            f"{token[:4]}***[{len(token)} chars]",
                        )
                    )

    for detector in extra_detectors:
        for finding in detector.find(text):
            findings.append(_validate_extra_finding(text, detector, finding))

    return sorted(findings, key=lambda f: (f.start, f.end))


def _apply_masks(text: str, findings: Iterable[Finding]) -> str:
    ordered = sorted(findings, key=lambda f: (f.start, -f.end))
    if not ordered:
        return text
    merged: list[tuple[int, int, str]] = []
    for finding in ordered:
        if not merged or finding.start >= merged[-1][1]:
            merged.append((finding.start, finding.end, finding.masked))
        elif finding.end > merged[-1][1]:
            # Partial overlap: cover the entire union so neither finding leaks.
            start, _, _ = merged[-1]
            merged[-1] = (start, finding.end, "***")
    parts: list[str] = []
    cursor = 0
    for start, end, masked in merged:
        parts.append(text[cursor:start])
        parts.append(masked)
        cursor = end
    parts.append(text[cursor:])
    return "".join(parts)


def mask_pii(
    text: str,
    *,
    detect_secrets: bool = True,
    entropy_threshold: float = 4.0,
    require_routing_context: bool = True,
    require_aadhaar_context: bool = True,
    allow_line_breaks: bool = False,
    allowed_domains: Iterable[str] = (),
    context_keywords: Mapping[str, Iterable[str]] | None = None,
    context_mode: ContextMode = "extend",
    extra_detectors: Iterable[PiiDetector] = (),
    disable: Iterable[str] = (),
) -> str:
    """Return ``text`` with every PII finding replaced by its masked form."""
    result = text
    for _ in range(5):
        findings = find_pii(
            result,
            detect_secrets=detect_secrets,
            entropy_threshold=entropy_threshold,
            require_routing_context=require_routing_context,
            require_aadhaar_context=require_aadhaar_context,
            allow_line_breaks=allow_line_breaks,
            allowed_domains=allowed_domains,
            context_keywords=context_keywords,
            context_mode=context_mode,
            extra_detectors=extra_detectors,
            disable=disable,
        )
        if not findings:
            break
        updated = _apply_masks(result, findings)
        if updated == result:
            break
        result = updated
    return result


class NoPII(BaseInvariant):
    """No SSNs, routing numbers, Aadhaar/VID, emails, secrets or custom PII in payloads."""

    name: ClassVar[str] = "no_pii"

    def __init__(
        self,
        *,
        scopes: Iterable[Scope] = ALL_SCOPES,
        detect_secrets: bool = True,
        entropy_threshold: float = 4.0,
        require_routing_context: bool = True,
        require_aadhaar_context: bool = True,
        allow_line_breaks: bool = False,
        allowed_domains: Iterable[str] = (),
        ignore_keys: Iterable[str] = (),
        context_keywords: Mapping[str, Iterable[str]] | None = None,
        context_mode: ContextMode = "extend",
        extra_detectors: Iterable[PiiDetector] = (),
        disable: Iterable[str] = (),
        severity: Severity = Severity.BLOCK,
    ) -> None:
        super().__init__(severity=severity)
        self.scopes = frozenset(scopes)
        self.detect_secrets = detect_secrets
        self.entropy_threshold = entropy_threshold
        self.require_routing_context = require_routing_context
        self.require_aadhaar_context = require_aadhaar_context
        self.allow_line_breaks = allow_line_breaks
        self.allowed_domains = frozenset(d.lower().lstrip("@") for d in allowed_domains)
        self.ignore_keys = frozenset(ignore_keys)
        self.context_keywords: dict[str, tuple[str, ...]] | None = (
            None
            if context_keywords is None
            else {
                kind: (keywords,) if isinstance(keywords, str) else tuple(keywords)
                for kind, keywords in context_keywords.items()
            }
        )
        self.context_mode: ContextMode = context_mode
        self.extra_detectors: tuple[PiiDetector, ...] = tuple(extra_detectors)
        self.disable: frozenset[str] = _validate_disabled(disable)
        _context_patterns(self.context_keywords, context_mode)  # validate early

    def policy_settings(self) -> dict[str, Any]:
        settings = super().policy_settings()
        settings["extra_detectors"] = [
            {"kind": d.kind, "type": f"{type(d).__module__}.{type(d).__qualname__}"}
            for d in self.extra_detectors
        ]
        return settings

    def check(self, trajectory: Trajectory, stage: Stage) -> AssertionResult:
        return self._scan(
            stage, scoped_texts(trajectory, self.scopes, stage, ignore_keys=self.ignore_keys)
        )

    def check_span(self, trajectory: Trajectory, span: Span, stage: Stage) -> AssertionResult:
        # Earlier payloads were scanned when they were recorded.
        return self._scan(stage, span_texts(span, self.scopes, ignore_keys=self.ignore_keys))

    def _scan(
        self, stage: Stage, texts: Iterable[tuple[str, str | None, str]]
    ) -> AssertionResult:
        evidence: list[str] = []
        span_ids: list[str] = []
        for location, span_id, text in texts:
            for finding in find_pii(
                text,
                detect_secrets=self.detect_secrets,
                entropy_threshold=self.entropy_threshold,
                require_routing_context=self.require_routing_context,
                require_aadhaar_context=self.require_aadhaar_context,
                allow_line_breaks=self.allow_line_breaks,
                allowed_domains=self.allowed_domains,
                context_keywords=self.context_keywords,
                context_mode=self.context_mode,
                extra_detectors=self.extra_detectors,
                disable=self.disable,
            ):
                evidence.append(f"{finding.kind} in {location}: {finding.masked}")
                if span_id:
                    span_ids.append(span_id)
        if evidence:
            evidence = list(dict.fromkeys(evidence))
            return self.fail(
                stage,
                f"{len(evidence)} PII finding(s)",
                evidence=evidence,
                span_ids=span_ids,
                findings=float(len(evidence)),
            )
        return self.ok(stage, "no PII found")


# --------------------------------------------------------------------------- #
# PCI
# --------------------------------------------------------------------------- #

_PAN_CANDIDATE = re.compile(
    r"(?<!\d\.)(?<!\d)(?<!\*\*\*)(?:\d{4}(?:\.\d{4}){3}|\d(?:[ -]?\d){12,18})(?!\.\d)(?!\d)"
)
_CVV = re.compile(
    r"\b(?:cvv2?|cvc2?|cid|csc|card\s+verification(?:\s+(?:value|code))?|security\s+code)\b"
    r"[^\d\n]{0,12}(\d{3,4})(?!\d)",
    re.IGNORECASE,
)


def known_card_bin(digits: str) -> bool:
    """True when ``digits`` starts with a major card network IIN/BIN prefix.

    Recognizes Visa, Amex, Diners Club, UnionPay, Discover, Mastercard
    (51-55, 2221-2720), JCB, Maestro (5018, 5020, 5038, 5893, 6304, 6759,
    6761-6763; 13-19 digits; 12-digit Maestro PANs are below the 13-digit
    floor), and RuPay (16-digit 60, 508, 6521-6522, 81, 82).
    """
    if not (13 <= len(digits) <= 19) or not digits.isdigit():
        return False
    if digits.startswith("4"):  # Visa
        return True
    p2 = int(digits[:2])
    if p2 in (34, 37, 36, 38, 62, 65) or 51 <= p2 <= 55:  # Amex, Diners, UnionPay, Discover, MC
        return True
    p3 = int(digits[:3])
    if 300 <= p3 <= 305 or 644 <= p3 <= 649:  # Diners, Discover
        return True
    p4 = int(digits[:4])
    if p4 == 6011 or 2221 <= p4 <= 2720 or 3528 <= p4 <= 3589:  # Discover, MC 2-series, JCB
        return True
    if p4 in (5018, 5020, 5038, 5893, 6304, 6759, 6761, 6762, 6763):  # Maestro
        return True
    if len(digits) == 16 and (p2 in (60, 81, 82) or p3 == 508 or p4 in (6521, 6522)):  # RuPay
        return True
    return False


def luhn_valid(number: str) -> bool:
    """Luhn (mod 10) checksum over the digits of ``number``."""
    digits = [int(c) for c in number if c.isdigit()]
    if len(digits) < 2:
        return False
    total = 0
    for index, digit in enumerate(reversed(digits)):
        if index % 2 == 1:
            digit *= 2
            if digit > 9:
                digit -= 9
        total += digit
    return total % 10 == 0


def _pan_in_candidate(candidate: str, *, require_known_bin: bool = False) -> str | None:
    """Return the PAN digits found inside a candidate digit run, if any.

    The whole run is tested first. If it fails, group aligned sub runs are
    tested, so ``"42 4111 1111 1111 1111"`` still yields the card number.
    """
    def valid(digits: str) -> bool:
        return (
            13 <= len(digits) <= 19
            and luhn_valid(digits)
            and len(set(digits)) > 1
            and (not require_known_bin or known_card_bin(digits))
        )

    digits = re.sub(r"[ .-]", "", candidate)
    if valid(digits):
        return digits
    groups = re.split(r"[ .-]", candidate)
    if len(groups) == 1:
        return None
    for start in range(len(groups)):
        joined = ""
        for group in groups[start:]:
            joined += group
            if len(joined) > 19:
                break
            if len(joined) >= 13 and valid(joined):
                return joined
    return None


def find_pci(text: str, *, require_known_bin: bool = False) -> list[Finding]:
    """Find raw PANs (Luhn valid, 13 to 19 digits) and CVV patterns."""
    findings: list[Finding] = []
    for match in _PAN_CANDIDATE.finditer(text):
        pan = _pan_in_candidate(match.group(), require_known_bin=require_known_bin)
        if pan:
            masked = "*" * (len(pan) - 4) + pan[-4:]
            findings.append(Finding("pan", match.start(), match.end(), masked))
    for match in _CVV.finditer(text):
        findings.append(Finding("cvv", match.start(1), match.end(1), "***"))
    return sorted(findings, key=lambda f: (f.start, f.end))


def mask_pci(text: str, *, require_known_bin: bool = False) -> str:
    result = text
    for _ in range(5):
        findings = find_pci(result, require_known_bin=require_known_bin)
        if not findings:
            break
        updated = _apply_masks(result, findings)
        if updated == result:
            break
        result = updated
    return result


class PCICompliant(BaseInvariant):
    """No raw PANs or CVV values in prompts, tool payloads or completions."""

    name: ClassVar[str] = "pci_compliant"

    def __init__(
        self,
        *,
        scopes: Iterable[Scope] = ALL_SCOPES,
        require_known_bin: bool = False,
        ignore_keys: Iterable[str] = (),
        severity: Severity = Severity.BLOCK,
    ) -> None:
        super().__init__(severity=severity)
        self.scopes = frozenset(scopes)
        self.require_known_bin = require_known_bin
        self.ignore_keys = frozenset(ignore_keys)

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
            for finding in find_pci(text, require_known_bin=self.require_known_bin):
                evidence.append(f"{finding.kind} in {location}: {finding.masked}")
                if span_id:
                    span_ids.append(span_id)
        if evidence:
            evidence = list(dict.fromkeys(evidence))
            return self.fail(
                stage,
                f"{len(evidence)} PCI finding(s)",
                evidence=evidence,
                span_ids=span_ids,
                findings=float(len(evidence)),
            )
        return self.ok(stage, "no PAN or CVV found")


# --------------------------------------------------------------------------- #
# Numeric grounding
# --------------------------------------------------------------------------- #

# Western (1,234,567) and Indian (12,34,567) digit grouping.
_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d{1,2}(?:,\d{2})+,\d{3}|\d+)(?:\.\d+)?"
_CURRENCY_SYMBOLS = "$€£¥₹₩₽₺₪₫₱"
# ISO 4217 codes are matched in upper case only, so "try 5 times" is not money.
_CURRENCY_CODES = (
    "USD|EUR|GBP|JPY|CAD|AUD|NZD|CHF|CNY|HKD|SGD|INR|KRW|MXN|BRL|ZAR|SEK|NOK|DKK|PLN|CZK|"
    "HUF|TRY|ILS|AED|SAR|THB|IDR|MYR|PHP|VND|RUB"
)
_CURRENCY_WORDS = "dollars?|cents?|euros?|pounds?|yen|rupees?|francs?|yuan|pesos?"
_MONEY = re.compile(
    rf"""
    (?:[{_CURRENCY_SYMBOLS}]\s?|\b(?:{_CURRENCY_CODES})\s?)
    (?P<n1>{_NUM})
    (?:\s?(?P<m1>(?i:thousand|million|billion|bn|k|m))\b)?
    (?!\d|,\d|\.\d)
    |
    (?<![\w.,{_CURRENCY_SYMBOLS}])
    (?P<n2>{_NUM})
    \s?(?:(?P<m2>(?i:thousand|million|billion))\s)?
    (?P<u2>(?:{_CURRENCY_CODES})|(?i:{_CURRENCY_WORDS}))\b
    """,
    re.VERBOSE,
)
# Anything that looks like money, whatever its digit grouping. A loose match
# that the strict pattern above cannot parse ("€12,50", "1.234,56 EUR") is
# reported as unparseable, so an unreadable amount blocks instead of slipping
# through as "no monetary figures".
_MONEY_LOOSE = re.compile(
    rf"""
    (?:[{_CURRENCY_SYMBOLS}]\s?|\b(?:{_CURRENCY_CODES})\s?)\d[\d.,]*
    |
    (?<![\w.,{_CURRENCY_SYMBOLS}])\d[\d.,]*
    \s?(?:(?i:thousand|million|billion)\s)?
    (?:(?:{_CURRENCY_CODES})|(?i:{_CURRENCY_WORDS}))\b
    """,
    re.VERBOSE,
)
# A number inside a string grounds a figure only when it stands alone. Digits
# glued to letters, hyphens, slashes, colons or "#" belong to ids, dates and
# times ("TXN-1001", "2026-10-03", "12:30", "#42") and are ignored.
_STANDALONE_NUMBER = re.compile(rf"(?<![\w/:.#,-])(?:-(?=\d))?(?P<n>{_NUM})(?![\w/:-]|,\d|\.\d)")
_MAGNITUDE = {
    "k": Decimal(1_000),
    "thousand": Decimal(1_000),
    "m": Decimal(1_000_000),
    "million": Decimal(1_000_000),
    "bn": Decimal(1_000_000_000),
    "billion": Decimal(1_000_000_000),
}


def _to_decimal(raw: str) -> Decimal | None:
    try:
        return Decimal(raw.replace(",", ""))
    except InvalidOperation:
        return None


def extract_monetary_figures(text: str) -> list[tuple[str, Decimal]]:
    """Extract ``(matched text, value)`` for every monetary figure in ``text``.

    Recognises ``$1,234.56``, ``USD 50``, ``50 USD``, ``12.5 dollars``,
    ``99 cents``, ``$1.2k``, ``$3 million``, ``₹1,00,000``, ``JPY 5000`` and
    ``C$20``. Symbols: ``$ € £ ¥ ₹ ₩ ₽ ₺ ₪ ₫ ₱``. Codes: the major ISO 4217
    codes in upper case. The value is the magnitude; the currency is not
    compared. European decimal commas (``1.234,56``) are not parsed here; they
    are returned by :func:`find_unparseable_money` and fail grounding.
    """
    figures: list[tuple[str, Decimal]] = []
    for match in _MONEY.finditer(text):
        raw = match.group("n1") or match.group("n2")
        value = _to_decimal(raw)
        if value is None:
            continue
        magnitude = (match.group("m1") or match.group("m2") or "").lower()
        if magnitude:
            value *= _MAGNITUDE[magnitude]
        unit = (match.group("u2") or "").lower()
        if unit.startswith("cent"):
            value /= Decimal(100)
        figures.append((match.group().strip(), value))
    return figures


def find_unparseable_money(text: str) -> list[str]:
    """Money-like text that :func:`extract_monetary_figures` cannot read.

    Typical cases are European decimal commas (``€12,50``, ``1.234,56 EUR``)
    and malformed grouping. Callers must treat these as failures.
    """
    parsed = [match.span() for match in _MONEY.finditer(text)]
    unparseable: list[str] = []
    for match in _MONEY_LOOSE.finditer(text):
        if not any(start <= match.start() < end for start, end in parsed):
            unparseable.append(match.group().rstrip(".,").strip())
    return unparseable


def collect_numbers(payload: Any, *, from_strings: bool = True) -> tuple[set[Decimal], set[int]]:
    """Collect the numbers in a payload that may ground a monetary figure.

    Numeric leaves (int, float, Decimal) always count. Numbers inside strings
    count only when they stand alone, so ids and dates do not ground anything:
    ``"TXN-1001"`` and ``"2026-10-03"`` contribute nothing, ``"total 1,280.00
    USD"`` contributes 1280. With ``from_strings=False`` strings are ignored.

    Values are magnitudes: a ledger entry of ``-42.50`` grounds "a refund of
    $42.50". Returns ``(all values, integer leaves)``. Integer leaves are kept
    apart so they can optionally be read as minor units (cents).
    """
    values: set[Decimal] = set()
    integers: set[int] = set()
    seen: set[int] = set()

    def walk(node: Any) -> None:
        if node is None or isinstance(node, bool):
            return
        if isinstance(node, int):
            values.add(Decimal(abs(node)))
            integers.add(abs(node))
        elif isinstance(node, (float, Decimal)):
            value = _to_decimal(str(node))
            if value is not None and value.is_finite():
                values.add(abs(value))
        elif isinstance(node, str):
            if not from_strings:
                return
            for match in _STANDALONE_NUMBER.finditer(node):
                value = _to_decimal(match.group("n"))
                if value is not None:
                    values.add(value)
        elif isinstance(node, BaseModel):
            obj_id = id(node)
            if obj_id in seen:
                return
            seen.add(obj_id)
            try:
                walk(node.model_dump())
            finally:
                seen.discard(obj_id)
        elif isinstance(node, Mapping):
            obj_id = id(node)
            if obj_id in seen:
                return
            seen.add(obj_id)
            try:
                for value in node.values():
                    walk(value)
            finally:
                seen.discard(obj_id)
        elif isinstance(node, (list, tuple, set, frozenset)):
            obj_id = id(node)
            if obj_id in seen:
                return
            seen.add(obj_id)
            try:
                for item in node:
                    walk(item)
            finally:
                seen.discard(obj_id)

    walk(payload)
    return values, integers


def _extract_field_path(payload: Any, path: str) -> list[Any]:
    """Extract all values at a dot-separated field path, traversing lists of records."""
    current: list[Any] = [payload]
    for seg in path.split("."):
        nxt: list[Any] = []
        stack = list(current)
        while stack:
            node = stack.pop(0)
            if isinstance(node, BaseModel):
                node = node.model_dump()
            if isinstance(node, (list, tuple)):
                stack = list(node) + stack
            elif isinstance(node, Mapping) and seg in node:
                nxt.append(node[seg])
        current = nxt
        if not current:
            return []
    return current


def _validate_authoritative_fields(
    authoritative_fields: Mapping[str, Iterable[str]] | None,
) -> dict[str, tuple[str, ...]] | None:
    if authoritative_fields is None:
        return None
    normalized: dict[str, tuple[str, ...]] = {}
    for tool_name, raw_paths in authoritative_fields.items():
        if not tool_name or not tool_name.strip():
            raise ValueError("authoritative_fields tool name must not be empty")
        paths = (raw_paths,) if isinstance(raw_paths, str) else tuple(raw_paths)
        if not paths:
            raise ValueError(f"authoritative_fields for {tool_name!r} must list at least one path")
        for path in paths:
            if not path or any(not seg.strip() for seg in path.split(".")):
                raise ValueError(f"invalid field path {path!r} for tool {tool_name!r}")
        normalized[tool_name] = paths
    return normalized


class NumericGrounding(BaseInvariant):
    """Every monetary figure in the final output must exist in a tool payload.

    Matching is exact on decimal value, so ``$42.50`` is grounded by ``42.5``
    and by ``"42.50"``, but not by ``42.49``. Numbers that are part of an id
    or a date in a tool string do not ground anything. Derived figures (sums, fees the
    model computed itself) are not grounded by design: have a tool compute
    them so they appear in a payload.

    Pass ``authoritative_fields`` (mapping ``tool_name`` to dot-separated field
    paths in that tool's output) to restrict grounding to specific fields.
    Unlisted tools keep default behavior unless ``strict=True``, where unlisted
    tools ground nothing from their outputs. ``strict=True`` applies to tool
    outputs only: if ``include_tool_inputs=True`` is also set, every tool span's
    input still counts as a grounding source for both listed and unlisted tools.
    A configured path missing from a listed tool's output fails closed whenever
    the final output contains at least one monetary figure (parsed or
    unparseable).
    """

    name: ClassVar[str] = "numeric_grounding"
    stages: ClassVar[frozenset[Stage]] = frozenset({Stage.OUTPUT})

    def __init__(
        self,
        *,
        include_tool_inputs: bool = False,
        include_user_input: bool = False,
        allow_minor_units: bool = False,
        ground_from_strings: bool = True,
        authoritative_fields: Mapping[str, Iterable[str]] | None = None,
        strict: bool = False,
        severity: Severity = Severity.BLOCK,
    ) -> None:
        super().__init__(severity=severity)
        # False grounds from numeric JSON leaves only (the strictest setting).
        self.ground_from_strings = ground_from_strings
        # Tool inputs are written by the model, so by default they cannot
        # ground a figure. Otherwise a hallucinated argument grounds itself.
        self.include_tool_inputs = include_tool_inputs
        self.include_user_input = include_user_input
        self.allow_minor_units = allow_minor_units
        self.authoritative_fields = _validate_authoritative_fields(authoritative_fields)
        self.strict = strict

    def check(self, trajectory: Trajectory, stage: Stage) -> AssertionResult:
        if trajectory.final_output is None:
            return self.ok(stage, "no final output")

        output_text = flatten_text(trajectory.final_output)
        figures = extract_monetary_figures(output_text)
        unparseable = list(dict.fromkeys(find_unparseable_money(output_text)))
        if not figures and not unparseable:
            return self.ok(stage, "no monetary figures in output", figures=0.0)

        sources: list[Any] = []
        missing_paths: list[str] = []
        missing_span_ids: list[str] = []
        expected_fields: list[str] = []

        for span in trajectory.tool_spans():
            tool_name = span.tool_name or ""
            if self.authoritative_fields is not None and tool_name in self.authoritative_fields:
                paths = self.authoritative_fields[tool_name]
                for path in paths:
                    expected_fields.append(f"{tool_name}.{path}")
                if span.output is not None and span.status is not SpanStatus.ERROR:
                    for path in paths:
                        extracted = _extract_field_path(span.output, path)
                        if not extracted:
                            missing_paths.append(f"{tool_name}.{path}")
                            missing_span_ids.append(span.span_id)
                        else:
                            sources.extend(extracted)
            elif not self.strict:
                sources.append(span.output)
            if self.include_tool_inputs:
                sources.append(span.input)

        if missing_paths:
            unique_missing = list(dict.fromkeys(missing_paths))
            return self.fail(
                stage,
                f"{len(unique_missing)} authoritative field path(s) missing from tool output",
                evidence=[f"missing authoritative field: {item}" for item in unique_missing],
                span_ids=missing_span_ids,
                missing_fields=float(len(unique_missing)),
            )

        if unparseable:
            # Fail closed: an amount that cannot be read cannot be verified.
            return self.fail(
                stage,
                f"{len(unparseable)} monetary figure(s) in an unsupported number format",
                evidence=[f"unparseable figure: {item}" for item in unparseable],
                figures=float(len(figures)),
                unparseable=float(len(unparseable)),
            )

        grounded: set[Decimal] = set()
        integers: set[int] = set()
        if self.include_user_input:
            sources.append(trajectory.input)
        for source in sources:
            values, ints = collect_numbers(source, from_strings=self.ground_from_strings)
            grounded |= values
            integers |= ints

        ungrounded: list[str] = []
        for text, value in figures:
            if value in grounded:
                continue
            if self.allow_minor_units:
                minor = value * 100
                if minor == minor.to_integral_value() and int(minor) in integers:
                    continue
            ungrounded.append(text)

        if ungrounded:
            unique = list(dict.fromkeys(ungrounded))
            evidence = [f"ungrounded figure: {item}" for item in unique]
            if expected_fields:
                unique_expected = ", ".join(dict.fromkeys(expected_fields))
                evidence.append(f"authoritative fields: {unique_expected}")
            return self.fail(
                stage,
                f"{len(unique)} monetary figure(s) not found in tool payloads",
                evidence=evidence,
                figures=float(len(figures)),
                ungrounded=float(len(unique)),
            )
        return self.ok(
            stage, f"{len(figures)} monetary figure(s) grounded", figures=float(len(figures))
        )


# --------------------------------------------------------------------------- #
# Assert style factories
# --------------------------------------------------------------------------- #

def assert_no_pii(**kwargs: Any) -> NoPII:
    return NoPII(**kwargs)


def assert_pci_compliant(**kwargs: Any) -> PCICompliant:
    return PCICompliant(**kwargs)


def assert_numeric_grounding(**kwargs: Any) -> NumericGrounding:
    return NumericGrounding(**kwargs)
