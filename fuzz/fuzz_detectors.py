"""Atheris fuzz target for agent-invariant-eval detectors and masking."""

from __future__ import annotations

import sys

import atheris

with atheris.instrument_imports():
    from agent_eval.invariants.compliance import (
        extract_monetary_figures,
        find_pci,
        find_pii,
        mask_pci,
        mask_pii,
    )


def _check_findings(text: str, findings: list) -> None:
    for finding in findings:
        assert 0 <= finding.start < finding.end <= len(text), (
            f"invalid finding bounds: {finding!r} for len={len(text)}"
        )
        raw = text[finding.start : finding.end]
        assert raw not in finding.masked, (
            f"masked evidence leaked raw value: kind={finding.kind!r}"
        )


def test_one_input(data: bytes) -> None:
    fdp = atheris.FuzzedDataProvider(data)
    text = fdp.ConsumeUnicodeNoSurrogates(4096)

    pii_findings = find_pii(text)
    _check_findings(text, pii_findings)
    pii_masked = mask_pii(text)
    rem_pii = find_pii(pii_masked)
    assert rem_pii == [], f"find_pii(mask_pii(text)) not empty: {rem_pii!r}"
    assert mask_pii(pii_masked) == pii_masked, "mask_pii is not idempotent"

    pci_findings = find_pci(text)
    _check_findings(text, pci_findings)
    pci_masked = mask_pci(text)
    rem_pci = find_pci(pci_masked)
    assert rem_pci == [], f"find_pci(mask_pci(text)) not empty: {rem_pci!r}"
    assert mask_pci(pci_masked) == pci_masked, "mask_pci is not idempotent"

    figures = extract_monetary_figures(text)
    assert isinstance(figures, list)


def main() -> None:
    atheris.Setup(sys.argv, test_one_input)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
