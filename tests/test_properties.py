"""Property-based tests using Hypothesis for checksums, money parsing, masking, and robustness.

All check-digit helpers in this file are implemented from first principles rather than
reusing the library's own validation code.
"""

from __future__ import annotations

import os
import time
from decimal import Decimal

from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from agent_eval.invariants.compliance import (
    aba_checksum_valid,
    extract_monetary_figures,
    find_pci,
    find_pii,
    luhn_valid,
    mask_pci,
    mask_pii,
    verhoeff_valid,
)

settings.register_profile("ci", derandomize=True, max_examples=200)
if os.environ.get("HYPOTHESIS_PROFILE"):
    settings.load_profile(os.environ["HYPOTHESIS_PROFILE"])


# --------------------------------------------------------------------------- #
# First-principles check-digit helpers (independent of library implementation)
# --------------------------------------------------------------------------- #


def _luhn_check_digit(payload: str) -> str:
    """Compute the Luhn (mod 10) check digit for a string of decimal digits."""
    total = 0
    for idx, ch in enumerate(reversed(payload)):
        d = int(ch)
        if idx % 2 == 0:  # positions that will be at odd index once check digit is appended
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
    """Compute the Verhoeff check digit for a string of decimal digits."""
    c = 0
    for idx, ch in enumerate(reversed(payload)):
        c = _D5_MUL[c][_D5_PERM[(idx + 1) % 8][int(ch)]]
    return str(_D5_INV[c])


def _aba_check_digit(first8: str) -> str:
    """Compute the 9th digit of an ABA routing number using 3-7-1 weights."""
    d = [int(ch) for ch in first8]
    weighted = 3 * (d[0] + d[3] + d[6]) + 7 * (d[1] + d[4] + d[7]) + (d[2] + d[5])
    return str((10 - (weighted % 10)) % 10)


_ABA_PREFIXES = (
    [f"{n:02d}" for n in range(0, 13)]
    + [f"{n:02d}" for n in range(21, 33)]
    + [f"{n:02d}" for n in range(61, 73)]
    + ["80"]
)

_SAFE_TEXT = st.text(
    alphabet=st.characters(
        blacklist_categories=("Cs",),
        blacklist_characters="0123456789.-",
    ),
    max_size=40,
)


# --------------------------------------------------------------------------- #
# 1. Luhn
# --------------------------------------------------------------------------- #


@given(
    payload=st.text(alphabet="0123456789", min_size=12, max_size=18),
    delta=st.integers(min_value=1, max_value=9),
)
def test_luhn_valid_and_single_digit_mutation_fails(payload: str, delta: int) -> None:
    number = payload + _luhn_check_digit(payload)
    assert luhn_valid(number)
    for pos in range(len(number)):
        mutated_digit = str((int(number[pos]) + delta) % 10)
        mutated = number[:pos] + mutated_digit + number[pos + 1 :]
        assert not luhn_valid(mutated)


# --------------------------------------------------------------------------- #
# 2. Verhoeff
# --------------------------------------------------------------------------- #


@given(
    payload=st.text(alphabet="0123456789", min_size=1, max_size=18),
    delta=st.integers(min_value=1, max_value=9),
)
def test_verhoeff_valid_single_substitution_and_adjacent_transposition_fail(
    payload: str, delta: int
) -> None:
    number = payload + _verhoeff_check_digit(payload)
    assert verhoeff_valid(number)

    # Every single-digit substitution must be rejected.
    for pos in range(len(number)):
        mutated_digit = str((int(number[pos]) + delta) % 10)
        mutated = number[:pos] + mutated_digit + number[pos + 1 :]
        assert not verhoeff_valid(mutated)

    # Every adjacent transposition of unequal digits must be rejected.
    for pos in range(len(number) - 1):
        if number[pos] != number[pos + 1]:
            swapped = number[:pos] + number[pos + 1] + number[pos] + number[pos + 2 :]
            assert not verhoeff_valid(swapped)


# --------------------------------------------------------------------------- #
# 3. ABA routing number
# --------------------------------------------------------------------------- #


@given(
    prefix=st.sampled_from(_ABA_PREFIXES),
    middle=st.text(alphabet="0123456789", min_size=6, max_size=6),
    delta=st.integers(min_value=1, max_value=9),
)
def test_aba_valid_and_single_digit_mutation_fails(
    prefix: str, middle: str, delta: int
) -> None:
    first8 = prefix + middle
    routing = first8 + _aba_check_digit(first8)
    if routing == "000000000":
        return
    assert aba_checksum_valid(routing)
    for pos in range(9):
        mutated_digit = str((int(routing[pos]) + delta) % 10)
        mutated = routing[:pos] + mutated_digit + routing[pos + 1 :]
        assert not aba_checksum_valid(mutated)


# --------------------------------------------------------------------------- #
# 4. Money round trip
# --------------------------------------------------------------------------- #


@given(
    amount=st.decimals(
        min_value=Decimal("0.00"),
        max_value=Decimal("999999999.99"),
        allow_nan=False,
        allow_infinity=False,
        places=2,
    )
)
def test_money_round_trip_dollar_and_iso(amount: Decimal) -> None:
    dollar_str = f"${amount:,.2f}"
    iso_str = f"{amount:,.2f} USD"

    dollar_figs = extract_monetary_figures(f"Total: {dollar_str}.")
    iso_figs = extract_monetary_figures(f"Total: {iso_str}.")

    assert len(dollar_figs) == 1 and dollar_figs[0][1] == amount
    assert len(iso_figs) == 1 and iso_figs[0][1] == amount


# --------------------------------------------------------------------------- #
# 5. Masking safety (PAN, SSN, Aadhaar)
# --------------------------------------------------------------------------- #


@given(
    payload=st.text(alphabet="0123456789", min_size=12, max_size=18).filter(
        lambda s: len(set(s)) > 1
    ),
    before=_SAFE_TEXT,
    after=_SAFE_TEXT,
)
def test_pan_masking_never_leaks_raw_pan(payload: str, before: str, after: str) -> None:
    pan = payload + _luhn_check_digit(payload)
    if len(set(pan)) <= 1:
        return
    text = f"{before} {pan} {after}"
    findings = find_pci(text)
    assert any(f.kind == "pan" for f in findings)
    for f in findings:
        assert pan not in f.masked
    assert pan not in mask_pci(text)


@given(
    area=st.integers(min_value=1, max_value=899).filter(lambda a: a != 666),
    group=st.integers(min_value=1, max_value=99),
    serial=st.integers(min_value=1, max_value=9999),
    before=_SAFE_TEXT,
    after=_SAFE_TEXT,
)
def test_ssn_masking_never_leaks_raw_ssn(
    area: int, group: int, serial: int, before: str, after: str
) -> None:
    ssn = f"{area:03d}-{group:02d}-{serial:04d}"
    text = f"{before} {ssn} {after}"
    findings = find_pii(text)
    assert any(f.kind == "ssn" for f in findings)
    for f in findings:
        assert ssn not in f.masked
    assert ssn not in mask_pii(text)


@given(
    first_digit=st.sampled_from(list("23456789")),
    rest=st.text(alphabet="0123456789", min_size=10, max_size=10),
    before=_SAFE_TEXT,
    after=_SAFE_TEXT,
)
def test_aadhaar_masking_never_leaks_raw_aadhaar(
    first_digit: str, rest: str, before: str, after: str
) -> None:
    payload = first_digit + rest
    aadhaar = payload + _verhoeff_check_digit(payload)
    text = f"{before} aadhaar: {aadhaar} {after}"
    findings = find_pii(text)
    assert any(f.kind == "aadhaar" for f in findings)
    for f in findings:
        assert aadhaar not in f.masked
    assert aadhaar not in mask_pii(text)


# --------------------------------------------------------------------------- #
# 6. Robustness (no crashes, < 1s per call on arbitrary Unicode up to 5000 chars)
# --------------------------------------------------------------------------- #


@settings(suppress_health_check=[HealthCheck.too_slow], deadline=None)
@given(text=st.text(min_size=0, max_size=5000))
def test_detectors_never_raise_and_finish_under_one_second(text: str) -> None:
    for fn in (find_pii, find_pci, extract_monetary_figures):
        start = time.perf_counter()
        fn(text)
        elapsed = time.perf_counter() - start
        assert elapsed < 1.0, f"{fn.__name__} took {elapsed:.3f}s on {len(text)} chars"
