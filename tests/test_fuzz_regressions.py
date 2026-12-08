"""Regression tests for inputs discovered by the Atheris fuzz target."""

from __future__ import annotations

from pathlib import Path

from agent_eval.invariants.compliance import (
    extract_monetary_figures,
    find_pci,
    find_pii,
    mask_pci,
    mask_pii,
)

CORPUS_DIR = Path(__file__).resolve().parent.parent / "fuzz" / "corpus"


def _assert_masking_invariants(text: str) -> None:
    for finding in find_pii(text):
        assert 0 <= finding.start < finding.end <= len(text)
        assert text[finding.start : finding.end] not in finding.masked
    pii_masked = mask_pii(text)
    assert find_pii(pii_masked) == []
    assert mask_pii(pii_masked) == pii_masked

    for finding in find_pci(text):
        assert 0 <= finding.start < finding.end <= len(text)
        assert text[finding.start : finding.end] not in finding.masked
    pci_masked = mask_pci(text)
    assert find_pci(pci_masked) == []
    assert mask_pci(pci_masked) == pci_masked

    assert isinstance(extract_monetary_figures(text), list)


def test_fuzz_seed_corpus_entries() -> None:
    seeds = sorted(p for p in CORPUS_DIR.iterdir() if p.is_file())
    assert seeds, "expected at least one committed fuzz seed"
    for seed in seeds:
        raw = seed.read_bytes()
        for encoding in ("utf-8", "latin1"):
            _assert_masking_invariants(raw.decode(encoding, errors="replace"))


def test_overlapping_pan_candidates_masking_clean_and_idempotent() -> None:
    # Adjacent card-like digit runs where masked last-4 digits sit next to following digits.
    samples = [
        "Q-663 4111-1111-1111-1111 1111-4111-1111-1111 32-633O",
        "Q-663 33-6666373333663 33-6666373333693 33-663332 2-66 33-633O",
    ]
    for text in samples:
        assert find_pci(text), f"expected at least one Luhn-valid PAN candidate in {text!r}"
        _assert_masking_invariants(text)


def test_double_at_email_masking_clean_and_idempotent() -> None:
    text = "111111110@II.RI6340470@II.RILHQ"
    assert find_pii(text), "expected email finding"
    _assert_masking_invariants(text)


def test_ssn_inside_email_masking_clean_and_idempotent() -> None:
    samples = [
        "Q41111\r-331-33-1666-663-3350@II.R555+4I5p",
        "Q4V1111\r-331-33-1666-63-3350@I-331-33-1666-63-3350@II.R53",
    ]
    for text in samples:
        assert find_pii(text), f"expected PII findings in {text!r}"
        _assert_masking_invariants(text)
