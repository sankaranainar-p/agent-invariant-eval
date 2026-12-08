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


def _check_findings(text: str, findings: list, masked_text: str) -> None:
    for finding in findings:
        assert 0 <= finding.start < finding.end <= len(text), (
            f"invalid finding bounds: {finding!r} for len={len(text)}"
        )
        raw = text[finding.start : finding.end]
        assert raw not in finding.masked, (
            f"masked evidence leaked raw value: kind={finding.kind!r}"
        )
        if len(raw) >= 6 and text.count(raw) == 1:
            assert raw not in masked_text, (
                f"masked output leaked raw value: kind={finding.kind!r}"
            )


def test_one_input(data: bytes) -> None:
    fdp = atheris.FuzzedDataProvider(data)
    text = fdp.ConsumeUnicodeNoSurrogates(4096)

    pii_findings = find_pii(text)
    pii_masked = mask_pii(text)
    _check_findings(text, pii_findings, pii_masked)

    pci_findings = find_pci(text)
    pci_masked = mask_pci(text)
    _check_findings(text, pci_findings, pci_masked)

    figures = extract_monetary_figures(text)
    assert isinstance(figures, list)


def main() -> None:
    atheris.Setup(sys.argv, test_one_input)
    atheris.Fuzz()


if __name__ == "__main__":
    main()
