"""Run synthetic accuracy evaluation on the held-out test split and optional regression gate.

Usage:
    python evaluation/run_accuracy.py --json evaluation/baseline.json --markdown docs/accuracy.md
    python evaluation/run_accuracy.py --check-baseline evaluation/baseline.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from corpus import Sample, build_split

from agent_eval.invariants.compliance import (
    extract_monetary_figures,
    find_pci,
    find_pii,
    mask_pci,
    mask_pii,
)

DEV_SEED = 202601
TEST_SEED = 202602
DEFAULT_N = 2000
MAX_DROP = 0.02


def _predict(kind: str, text: str) -> bool:
    if kind in ("pan", "cvv"):
        return any(f.kind == kind for f in find_pci(text))
    if kind in ("money", "money_json_escaped"):
        return bool(extract_monetary_figures(text))
    if kind == "high_entropy_secret":
        # Random 36-char tokens may match either high_entropy_secret or a known_secret prefix.
        return any(f.kind in ("high_entropy_secret", "known_secret") for f in find_pii(text))
    return any(f.kind == kind for f in find_pii(text))


def _safe_example(sample: Sample) -> str:
    masked = mask_pci(mask_pii(sample.text))
    if len(masked) > 120:
        masked = masked[:117] + "..."
    return f"[{sample.masked_hint}] {masked}"


def evaluate_split(seed: int = TEST_SEED, n: int = DEFAULT_N) -> dict[str, Any]:
    split = build_split(seed=seed, n_pos=n, n_neg=n)
    detectors: dict[str, dict[str, Any]] = {}
    for kind, samples in split.items():
        tp = fp = tn = fn = 0
        fp_examples: list[str] = []
        fn_examples: list[str] = []
        for s in samples:
            pred = _predict(kind, s.text)
            if s.positive and pred:
                tp += 1
            elif not s.positive and pred:
                fp += 1
                if len(fp_examples) < 5:
                    fp_examples.append(_safe_example(s))
            elif s.positive and not pred:
                fn += 1
                if len(fn_examples) < 5:
                    fn_examples.append(_safe_example(s))
            else:
                tn += 1
        precision = tp / (tp + fp) if (tp + fp) else 1.0
        recall = tp / (tp + fn) if (tp + fn) else 1.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        detectors[kind] = {
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "fp_examples": fp_examples,
            "fn_examples": fn_examples,
        }
    return {
        "dev_seed": DEV_SEED,
        "test_seed": seed,
        "positives_per_kind": n,
        "negatives_per_kind": n,
        "detectors": detectors,
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Detector Accuracy (Synthetic Corpus)",
        "",
        "These numbers are measured on a **synthetic, held-out test split** generated with",
        f"`evaluation/corpus.py` (`test_seed={report['test_seed']}`, separate from",
        f"`dev_seed={report['dev_seed']}`), with {report['positives_per_kind']:,} positives and",
        f"{report['negatives_per_kind']:,} hard negatives per detector kind. They are",
        "reproducible synthetic benchmarks, **not** real-world accuracy guarantees.",
        "",
        "## Results (held-out test split)",
        "",
        "| Detector | Precision | Recall | F1 | FP | FN |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for kind, m in report["detectors"].items():
        lines.append(
            f"| `{kind}` | {m['precision']:.2%} | {m['recall']:.2%} | {m['f1']:.2%} "
            f"| {m['fp']} | {m['fn']} |"
        )

    lines += ["", "## Sample false positives and false negatives (masked)", ""]
    any_examples = False
    for kind, m in report["detectors"].items():
        if m["fp_examples"] or m["fn_examples"]:
            any_examples = True
            lines.append(f"### `{kind}`")
            lines.append("")
            if m["fp_examples"]:
                lines.append("False positives (up to 5):")
                for ex in m["fp_examples"]:
                    lines.append(f"- `{ex}`")
            if m["fn_examples"]:
                lines.append("False negatives (up to 5):")
                for ex in m["fn_examples"]:
                    lines.append(f"- `{ex}`")
            lines.append("")
    if not any_examples:
        lines.append("No false positives or false negatives on the held-out split.")
        lines.append("")

    lines += [
        "## How the corpus is built",
        "",
        "- Positives use independent first-principles check-digit generators (Luhn, Verhoeff,",
        "  ABA 3-7-1), all supported formatting variants (spaces, dashes, dots, currency symbols,",
        "  ISO codes), and required context keywords where detectors enforce context gating.",
        "- Hard negatives include checksum-invalid lookalikes, IDs, dates, timestamps, decimals,",
        "  order numbers, already-masked values, and checksum-valid numbers placed next to",
        "  non-context words.",
        "- Values are embedded in JSON payloads, chat replies, and log lines.",
        "",
        "## Label decisions and sources",
        "",
        "- **`aadhaar_vid` leading digits:** Per UIDAI's",
        "  [Authentication Documents](https://uidai.gov.in/ecosystem/authentication-devices-documents/authentication-documents.html)",
        "  (Aadhaar Authentication API Specification 2.5 and Circular No. 1 of 2018), a 12-digit",
        "  Aadhaar number never starts with `0` or `1`, whereas a 16-digit Virtual ID (VID) is a",
        "  temporary, revocable random 16-digit number ending in a Verhoeff check digit with no",
        "  leading-digit exclusion. Leading `0`/`1` VIDs are valid positives, not negatives.",
        "- **`high_entropy_secret` hex tokens:** 32-char hex values in `secret=<hex>` log lines",
        "  are in scope as secrets (the `key=value` token mixes non-hex chars and high entropy)",
        "  and are not labeled as negatives.",
        "- **`money` vs `money_json_escaped`:** The main `money` corpus serializes JSON wrappers",
        "  with `ensure_ascii=False` (decoded Unicode strings, as received by Python code). Raw",
        "  ASCII-escaped JSON strings (`\\u00a3`, `\\u20ac`, `\\u20b9`, `\\u00a5`) are measured",
        "  separately in `money_json_escaped` and reported as a known limit.",
        "",
        "## Limits",
        "",
        "- **Same-author corpus:** The synthetic corpus formats were written by the same author as",
        "  the detectors. A 100% score means full coverage of the supported formats, **not**",
        "  adversarial robustness or real-world accuracy.",
        "- **Synthetic only:** generated distributions do not reflect real production traffic.",
        "- **JSON-escaped currency symbols:** `extract_monetary_figures()` operates on decoded",
        "  strings and does not decode `\\uXXXX` JSON escapes (0% recall on `money_json_escaped`).",
        "- **English-centric context keywords:** default context keywords for SSN, routing",
        "  numbers, and Aadhaar are English; non-English deployments need `context_keywords`.",
        "- **Structured identifiers only:** does not cover free-text PII such as person names,",
        "  street addresses, or medical notes.",
        "",
        "## Reproduce",
        "",
        "```bash",
        "python evaluation/run_accuracy.py --check-baseline evaluation/baseline.json",
        "```",
        "",
    ]
    return "\n".join(lines)


def check_baseline(report: dict[str, Any], baseline_path: Path) -> list[str]:
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    failures: list[str] = []
    for kind, base_m in baseline["detectors"].items():
        cur_m = report["detectors"].get(kind)
        if cur_m is None:
            failures.append(f"{kind}: missing from current evaluation")
            continue
        for metric in ("precision", "recall"):
            drop = base_m[metric] - cur_m[metric]
            if drop > MAX_DROP:
                failures.append(
                    f"{kind} {metric} dropped by {drop:.2%} "
                    f"(baseline {base_m[metric]:.2%} -> current {cur_m[metric]:.2%})"
                )
    return failures


def main() -> int:
    parser = argparse.ArgumentParser(description="Run synthetic accuracy evaluation.")
    parser.add_argument("--seed", type=int, default=TEST_SEED)
    parser.add_argument("--count", type=int, default=DEFAULT_N)
    parser.add_argument("--json", type=Path, default=None)
    parser.add_argument("--markdown", type=Path, default=None)
    parser.add_argument("--check-baseline", type=Path, default=None)
    args = parser.parse_args()

    report = evaluate_split(seed=args.seed, n=args.count)
    md = render_markdown(report)
    print(md)

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(md, encoding="utf-8")
    if args.check_baseline:
        failures = check_baseline(report, args.check_baseline)
        if failures:
            print("Accuracy regression gate FAILED:", file=sys.stderr)
            for msg in failures:
                print(f"  - {msg}", file=sys.stderr)
            return 1
        print("Accuracy regression gate PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
