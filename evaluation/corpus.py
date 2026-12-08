"""Deterministic synthetic corpus generator for detector accuracy evaluation.

Generates at least 2,000 positives and 2,000 hard negatives per detector kind, planted in
realistic surrounding text (JSON payloads, chat replies, and log lines). All identifiers are
synthetically generated from a fixed PRNG seed; no real PII, secrets, or card numbers are used.
"""

from __future__ import annotations

import json
import random
import string
from dataclasses import dataclass

# --------------------------------------------------------------------------- #
# Independent check-digit helpers (first principles)
# --------------------------------------------------------------------------- #


def _luhn_check_digit(payload: str) -> str:
    total = 0
    for idx, ch in enumerate(reversed(payload)):
        d = int(ch)
        if idx % 2 == 0:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return str((10 - (total % 10)) % 10)


_D5_MUL: tuple[tuple[int, ...], ...] = (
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
_D5_PERM: tuple[tuple[int, ...], ...] = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9),
    (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2),
    (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0),
    (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5),
    (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)
_D5_INV: tuple[int, ...] = (0, 4, 3, 2, 1, 5, 6, 7, 8, 9)


def _verhoeff_check_digit(payload: str) -> str:
    c = 0
    for idx, ch in enumerate(reversed(payload)):
        c = _D5_MUL[c][_D5_PERM[(idx + 1) % 8][int(ch)]]
    return str(_D5_INV[c])


def _aba_check_digit(first8: str) -> str:
    d = [int(ch) for ch in first8]
    weighted = 3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5])
    return str((10 - (weighted % 10)) % 10)


_ABA_PREFIXES = (
    [f"{n:02d}" for n in range(0, 13)]
    + [f"{n:02d}" for n in range(21, 33)]
    + [f"{n:02d}" for n in range(61, 73)]
    + ["80"]
)

_CARD_PREFIXES = ["4", "51", "52", "53", "54", "55", "34", "37", "6011", "3528", "2221"]


@dataclass(frozen=True, slots=True)
class Sample:
    kind: str
    positive: bool
    text: str
    masked_hint: str


def _wrap(rng: random.Random, value: str, key: str = "note") -> str:
    """Plant a value inside a realistic JSON payload, chat reply, or log line."""
    style = rng.randrange(3)
    req_id = rng.randint(1000, 9999)
    if style == 0:
        return json.dumps(
            {"event": "dispute_check", "req": f"REQ-{req_id}", key: value},
            ensure_ascii=False,
        )
    if style == 1:
        return f"Agent reply for ticket T-{req_id}: please review {value} before closing."
    return f"2026-12-07T14:22:10Z INFO worker req=REQ-{req_id} {key}={value} status=ok"


def _digits(rng: random.Random, length: int) -> str:
    return "".join(rng.choice(string.digits) for _ in range(length))


def _bad_luhn(rng: random.Random, length: int) -> str:
    payload = _digits(rng, length - 1)
    good = int(_luhn_check_digit(payload))
    bad = str((good + rng.randint(1, 9)) % 10)
    return payload + bad


def _good_pan(rng: random.Random) -> str:
    prefix = rng.choice(_CARD_PREFIXES)
    length = 15 if prefix in ("34", "37") else 16
    payload = prefix + _digits(rng, length - 1 - len(prefix))
    raw = payload + _luhn_check_digit(payload)
    fmt = rng.randrange(4)
    if fmt == 0:
        return raw
    if fmt == 1 and length == 16:
        return f"{raw[:4]} {raw[4:8]} {raw[8:12]} {raw[12:]}"
    if fmt == 2 and length == 16:
        return f"{raw[:4]}-{raw[4:8]}-{raw[8:12]}-{raw[12:]}"
    if fmt == 3 and length == 16:
        return f"{raw[:4]}.{raw[4:8]}.{raw[8:12]}.{raw[12:]}"
    return f"{raw[:4]} {raw[4:10]} {raw[10:]}"


def _gen_pan(rng: random.Random, n_pos: int, n_neg: int) -> list[Sample]:
    out: list[Sample] = []
    for _ in range(n_pos):
        pan = _good_pan(rng)
        digits = "".join(c for c in pan if c.isdigit())
        out.append(Sample("pan", True, _wrap(rng, pan, "card"), f"************{digits[-4:]}"))
    for i in range(n_neg):
        kind = i % 5
        if kind == 0:
            val = _bad_luhn(rng, 16)
        elif kind == 1:
            val = f"************{_digits(rng, 4)}"
        elif kind == 2:
            val = f"0.{_digits(rng, 16)}"  # decimal float
        elif kind == 3:
            val = f"{rng.randint(1700000000, 1799999999)}.{_digits(rng, 6)}"  # epoch timestamp
        else:
            val = f"ORD-{_digits(rng, 4)}-{_digits(rng, 4)}-{_digits(rng, 4)}"
        out.append(Sample("pan", False, _wrap(rng, val, "ref"), val[:12]))
    return out


def _gen_cvv(rng: random.Random, n_pos: int, n_neg: int) -> list[Sample]:
    labels = ["CVV", "cvv2", "CVC", "CVC2", "CID", "CSC", "security code", "card verification code"]
    out: list[Sample] = []
    for _ in range(n_pos):
        lbl = rng.choice(labels)
        code = _digits(rng, rng.choice([3, 4]))
        sep = rng.choice([": ", " ", " is "])
        out.append(Sample("cvv", True, _wrap(rng, f"{lbl}{sep}{code}", "detail"), f"{lbl} ***"))
    for i in range(n_neg):
        kind = i % 4
        if kind == 0:
            val = f"port {rng.randint(100, 9999)}"
        elif kind == 1:
            val = f"status code {rng.randint(200, 504)}"
        elif kind == 2:
            val = "CVV ***"
        else:
            val = f"order item count {rng.randint(100, 999)}"
        out.append(Sample("cvv", False, _wrap(rng, val, "detail"), val))
    return out


def _gen_ssn(rng: random.Random, n_pos: int, n_neg: int) -> list[Sample]:
    out: list[Sample] = []
    for i in range(n_pos):
        area = rng.randint(1, 899)
        while area == 666:
            area = rng.randint(1, 899)
        group = rng.randint(1, 99)
        serial = rng.randint(1, 9999)
        if i % 3 == 0:
            raw = f"{area:03d}{group:02d}{serial:04d}"
            kw = rng.choice(["SSN", "social security", "tax id"])
            val = f"{kw}: {raw}"
        else:
            sep = "-" if i % 3 == 1 else " "
            val = f"{area:03d}{sep}{group:02d}{sep}{serial:04d}"
        out.append(Sample("ssn", True, _wrap(rng, val, "customer"), f"***-**-{serial:04d}"))
    for i in range(n_neg):
        kind = i % 5
        if kind == 0:
            val = f"000-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}"
        elif kind == 1:
            val = f"666-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}"
        elif kind == 2:
            val = f"9{rng.randint(10, 99)}-{rng.randint(10, 99)}-{rng.randint(1000, 9999)}"
        elif kind == 3:
            val = f"***-**-{rng.randint(1000, 9999)}"
        else:
            val = f"order_id {_digits(rng, 9)}"  # bare 9 digits without SSN keyword
        out.append(Sample("ssn", False, _wrap(rng, val, "customer"), val[:16]))
    return out


def _gen_routing(rng: random.Random, n_pos: int, n_neg: int) -> list[Sample]:
    out: list[Sample] = []
    for _ in range(n_pos):
        while True:
            first8 = rng.choice(_ABA_PREFIXES) + _digits(rng, 6)
            rtn = first8 + _aba_check_digit(first8)
            if rtn != "000000000":
                break
        kw = rng.choice(["routing", "ABA", "RTN", "routing_number"])
        out.append(
            Sample("routing_number", True, _wrap(rng, f"{kw} {rtn}", "bank"), f"*****{rtn[-4:]}")
        )
    for i in range(n_neg):
        kind = i % 4
        if kind == 0:
            # Valid ABA checksum, but no routing keyword (non-context word).
            first8 = rng.choice(_ABA_PREFIXES) + _digits(rng, 6)
            rtn = first8 + _aba_check_digit(first8)
            val = f"shipment {rtn}"
        elif kind == 1:
            # Routing keyword present, but invalid checksum.
            first8 = rng.choice(_ABA_PREFIXES) + _digits(rng, 6)
            bad_last = str((int(_aba_check_digit(first8)) + rng.randint(1, 9)) % 10)
            val = f"routing {first8}{bad_last}"
        elif kind == 2:
            # Invalid Federal Reserve prefix (e.g. 55).
            first8 = "55" + _digits(rng, 6)
            val = f"routing {first8}{_aba_check_digit(first8)}"
        else:
            val = f"routing *****{_digits(rng, 4)}"
        out.append(Sample("routing_number", False, _wrap(rng, val, "bank"), val[:18]))
    return out


def _gen_email(rng: random.Random, n_pos: int, n_neg: int) -> list[Sample]:
    domains = ["example.com", "corp-mail.org", "sub.demo.net", "test.io"]
    out: list[Sample] = []
    for _ in range(n_pos):
        local = f"user.{_digits(rng, 4)}"
        dom = rng.choice(domains)
        addr = f"{local}@{dom}"
        out.append(Sample("email", True, _wrap(rng, addr, "contact"), f"u***@{dom}"))
    for i in range(n_neg):
        kind = i % 4
        if kind == 0:
            val = f"handle_at_example_dot_com_{rng.randint(10, 99)}"
        elif kind == 1:
            val = f"@username_{rng.randint(100, 999)}"
        elif kind == 2:
            val = "user@localhost"
        else:
            val = f"https://example.com/users/{rng.randint(100, 999)}"
        out.append(Sample("email", False, _wrap(rng, val, "contact"), val[:20]))
    return out


def _gen_known_secret(rng: random.Random, n_pos: int, n_neg: int) -> list[Sample]:
    alnum = string.ascii_letters + string.digits
    upper_alnum = string.ascii_uppercase + string.digits
    out: list[Sample] = []
    for i in range(n_pos):
        kind = i % 5
        if kind == 0:
            tok = "AKIA" + "".join(rng.choice(upper_alnum) for _ in range(16))
        elif kind == 1:
            tok = "ghp_" + "".join(rng.choice(alnum) for _ in range(36))
        elif kind == 2:
            tok = "sk_live_" + "".join(rng.choice(alnum) for _ in range(24))
        elif kind == 3:
            tok = "sk-proj-" + "".join(rng.choice(alnum) for _ in range(28))
        else:
            tok = "xoxb-" + _digits(rng, 10) + "-" + "".join(rng.choice(alnum) for _ in range(16))
        out.append(Sample("known_secret", True, _wrap(rng, tok, "token"), f"{tok[:4]}***"))
    for i in range(n_neg):
        kind = i % 4
        if kind == 0:
            val = "AKIA***[20 chars]"  # already masked
        elif kind == 1:
            val = "0123456789abcdef" * 2  # hex hash
        elif kind == 2:
            val = f"550e8400-e29b-41d4-a716-{_digits(rng, 12)}"  # UUID
        else:
            val = f"sk_short_{rng.randint(100, 999)}"
        out.append(Sample("known_secret", False, _wrap(rng, val, "token"), val[:16]))
    return out


def _gen_high_entropy(rng: random.Random, n_pos: int, n_neg: int) -> list[Sample]:
    alphabet = string.ascii_letters + string.digits + "+/_="
    out: list[Sample] = []
    for _ in range(n_pos):
        # Guarantee mixed letters + digits and >= 4.0 bits/char Shannon entropy (36 random chars).
        tok = "K9" + "".join(rng.choice(alphabet) for _ in range(34))
        out.append(Sample("high_entropy_secret", True, _wrap(rng, tok, "secret"), f"{tok[:4]}***"))
    for i in range(n_neg):
        kind = i % 3
        if kind == 0:
            val = "a" * 28  # low entropy letters only
        elif kind == 1:
            val = "abababababababababababab1212"  # low entropy mixed
        else:
            val = "normal_configuration_identifier_name"  # letters + underscores only
        out.append(Sample("high_entropy_secret", False, _wrap(rng, val, "secret"), val[:16]))
    return out


def _gen_aadhaar(rng: random.Random, n_pos: int, n_neg: int) -> list[Sample]:
    out: list[Sample] = []
    for i in range(n_pos):
        payload = rng.choice("23456789") + _digits(rng, 10)
        raw = payload + _verhoeff_check_digit(payload)
        fmt = f"{raw[:4]} {raw[4:8]} {raw[8:]}" if i % 2 == 0 else raw
        kw = rng.choice(["aadhaar", "Aadhaar", "UIDAI"])
        out.append(Sample("aadhaar", True, _wrap(rng, f"{kw}: {fmt}", "id"), f"********{raw[-4:]}"))
    for i in range(n_neg):
        kind = i % 4
        if kind == 0:
            # Valid Verhoeff, no Aadhaar keyword
            payload = rng.choice("23456789") + _digits(rng, 10)
            raw = payload + _verhoeff_check_digit(payload)
            val = f"invoice {raw}"
        elif kind == 1:
            # Aadhaar keyword, invalid Verhoeff
            payload = rng.choice("23456789") + _digits(rng, 10)
            bad = str((int(_verhoeff_check_digit(payload)) + rng.randint(1, 9)) % 10)
            val = f"aadhaar: {payload}{bad}"
        elif kind == 2:
            # Starts with 0 or 1 (invalid Aadhaar)
            payload = rng.choice("01") + _digits(rng, 10)
            val = f"aadhaar: {payload}{_verhoeff_check_digit(payload)}"
        else:
            val = f"aadhaar: ********{_digits(rng, 4)}"
        out.append(Sample("aadhaar", False, _wrap(rng, val, "id"), val[:18]))
    return out


def _gen_aadhaar_vid(rng: random.Random, n_pos: int, n_neg: int) -> list[Sample]:
    out: list[Sample] = []
    for i in range(n_pos):
        # UIDAI VID is a 16-digit random number with Verhoeff check digit (0/1 leading allowed).
        payload = _digits(rng, 15)
        raw = payload + _verhoeff_check_digit(payload)
        fmt = f"{raw[:4]} {raw[4:8]} {raw[8:12]} {raw[12:]}" if i % 2 == 0 else raw
        kw = rng.choice(["VID", "virtual id", "aadhaar vid"])
        out.append(
            Sample("aadhaar_vid", True, _wrap(rng, f"{kw}: {fmt}", "id"), f"************{raw[-4:]}")
        )
    for i in range(n_neg):
        kind = i % 3
        if kind == 0:
            # Valid Verhoeff 16 digits, no VID keyword
            payload = _digits(rng, 15)
            raw = payload + _verhoeff_check_digit(payload)
            val = f"tracking {raw}"
        elif kind == 1:
            # VID keyword, invalid Verhoeff
            payload = _digits(rng, 15)
            bad = str((int(_verhoeff_check_digit(payload)) + rng.randint(1, 9)) % 10)
            val = f"virtual id: {payload}{bad}"
        else:
            val = f"VID: ************{_digits(rng, 4)}"
        out.append(Sample("aadhaar_vid", False, _wrap(rng, val, "id"), val[:18]))
    return out


def _gen_money(rng: random.Random, n_pos: int, n_neg: int) -> list[Sample]:
    out: list[Sample] = []
    for i in range(n_pos):
        dollars = rng.randint(1, 99999)
        cents = rng.randint(0, 99)
        fmt = i % 5
        if fmt == 0:
            val = f"${dollars:,}.{cents:02d}"
        elif fmt == 1:
            val = f"{dollars:,}.{cents:02d} USD"
        elif fmt == 2:
            val = f"EUR {dollars}.{cents:02d}"
        elif fmt == 3:
            val = f"{dollars} dollars"
        else:
            val = f"£{dollars:,}.{cents:02d}"
        out.append(Sample("money", True, _wrap(rng, val, "amount"), val))
    for i in range(n_neg):
        kind = i % 5
        if kind == 0:
            val = f"TXN-{rng.randint(1000, 9999)}"
        elif kind == 1:
            val = f"2026-{rng.randint(1, 12):02d}-{rng.randint(1, 28):02d}"
        elif kind == 2:
            val = f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}"
        elif kind == 3:
            val = f"try {rng.randint(1, 9)} times"
        else:
            val = f"version {rng.randint(1, 9)}.{rng.randint(0, 9)}.{rng.randint(0, 9)}"
        out.append(Sample("money", False, _wrap(rng, val, "info"), val))
    return out


def _gen_money_json_escaped(rng: random.Random, n_pos: int, n_neg: int) -> list[Sample]:
    """Non-ASCII currency symbols inside ASCII-escaped raw JSON strings (known limit)."""
    symbols = ["£", "€", "₹", "¥"]
    out: list[Sample] = []
    for i in range(n_pos):
        sym = symbols[i % len(symbols)]
        dollars = rng.randint(1, 99999)
        cents = rng.randint(0, 99)
        val = f"{sym}{dollars:,}.{cents:02d}"
        req_id = rng.randint(1000, 9999)
        raw_json = json.dumps(
            {"event": "dispute_check", "req": f"REQ-{req_id}", "amount": val},
            ensure_ascii=True,
        )
        out.append(Sample("money_json_escaped", True, raw_json, val))
    for _ in range(n_neg):
        req_id = rng.randint(1000, 9999)
        val = f"TXN-{rng.randint(1000, 9999)}"
        raw_json = json.dumps(
            {"event": "dispute_check", "req": f"REQ-{req_id}", "info": val},
            ensure_ascii=True,
        )
        out.append(Sample("money_json_escaped", False, raw_json, val))
    return out


GENERATORS = {
    "pan": _gen_pan,
    "cvv": _gen_cvv,
    "ssn": _gen_ssn,
    "routing_number": _gen_routing,
    "email": _gen_email,
    "known_secret": _gen_known_secret,
    "high_entropy_secret": _gen_high_entropy,
    "aadhaar": _gen_aadhaar,
    "aadhaar_vid": _gen_aadhaar_vid,
    "money": _gen_money,
    "money_json_escaped": _gen_money_json_escaped,
}


def build_split(seed: int, n_pos: int = 2000, n_neg: int = 2000) -> dict[str, list[Sample]]:
    """Build a deterministic labelled split with `n_pos` positives and `n_neg` hard negatives."""
    rng = random.Random(seed)
    return {kind: gen(rng, n_pos, n_neg) for kind, gen in GENERATORS.items()}
