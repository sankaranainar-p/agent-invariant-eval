# Detector Accuracy (Synthetic Corpus)

These numbers are measured on a **synthetic, held-out test split** generated with
`evaluation/corpus.py` (`test_seed=202602`, separate from
`dev_seed=202601`), with 2,000 positives and
2,000 hard negatives per detector kind. They are
reproducible synthetic benchmarks, **not** real-world accuracy guarantees.

## Results (held-out test split)

| Detector | Precision | Recall | F1 | FP | FN |
|---|---:|---:|---:|---:|---:|
| `pan` | 100.00% | 100.00% | 100.00% | 0 | 0 |
| `cvv` | 100.00% | 100.00% | 100.00% | 0 | 0 |
| `ssn` | 100.00% | 100.00% | 100.00% | 0 | 0 |
| `routing_number` | 100.00% | 100.00% | 100.00% | 0 | 0 |
| `email` | 100.00% | 100.00% | 100.00% | 0 | 0 |
| `known_secret` | 100.00% | 100.00% | 100.00% | 0 | 0 |
| `high_entropy_secret` | 100.00% | 100.00% | 100.00% | 0 | 0 |
| `aadhaar` | 100.00% | 100.00% | 100.00% | 0 | 0 |
| `aadhaar_vid` | 100.00% | 100.00% | 100.00% | 0 | 0 |
| `money` | 100.00% | 100.00% | 100.00% | 0 | 0 |
| `money_json_escaped` | 100.00% | 0.00% | 0.00% | 0 | 2000 |

## Sample false positives and false negatives (masked)

### `money_json_escaped`

False negatives (up to 5):
- `[£59,434.59] {"event": "dispute_check", "req": "REQ-6265", "amount": "\u00a359,434.59"}`
- `[€59,120.33] {"event": "dispute_check", "req": "REQ-8149", "amount": "\u20ac59,120.33"}`
- `[₹35,749.69] {"event": "dispute_check", "req": "REQ-9804", "amount": "\u20b935,749.69"}`
- `[¥83,432.91] {"event": "dispute_check", "req": "REQ-6353", "amount": "\u00a583,432.91"}`
- `[£60,375.14] {"event": "dispute_check", "req": "REQ-6598", "amount": "\u00a360,375.14"}`

## How the corpus is built

- Positives use independent first-principles check-digit generators (Luhn, Verhoeff,
  ABA 3-7-1), all supported formatting variants (spaces, dashes, dots, currency symbols,
  ISO codes), and required context keywords where detectors enforce context gating.
- Hard negatives include checksum-invalid lookalikes, IDs, dates, timestamps, decimals,
  order numbers, already-masked values, and checksum-valid numbers placed next to
  non-context words.
- Values are embedded in JSON payloads, chat replies, and log lines.

## Label decisions and sources

- **`aadhaar_vid` leading digits:** Per UIDAI's
  [Authentication Documents](https://uidai.gov.in/ecosystem/authentication-devices-documents/authentication-documents.html)
  (Aadhaar Authentication API Specification 2.5 and Circular No. 1 of 2018), a 12-digit
  Aadhaar number never starts with `0` or `1`, whereas a 16-digit Virtual ID (VID) is a
  temporary, revocable random 16-digit number ending in a Verhoeff check digit with no
  leading-digit exclusion. Leading `0`/`1` VIDs are valid positives, not negatives.
- **`high_entropy_secret` hex tokens:** 32-char hex values in `secret=<hex>` log lines
  are in scope as secrets (the `key=value` token mixes non-hex chars and high entropy)
  and are not labeled as negatives.
- **`money` vs `money_json_escaped`:** The main `money` corpus serializes JSON wrappers
  with `ensure_ascii=False` (decoded Unicode strings, as received by Python code). Raw
  ASCII-escaped JSON strings (`\u00a3`, `\u20ac`, `\u20b9`, `\u00a5`) are measured
  separately in `money_json_escaped` and reported as a known limit.

## Limits

- **Same-author corpus:** The synthetic corpus formats were written by the same author as
  the detectors. A 100% score means full coverage of the supported formats, **not**
  adversarial robustness or real-world accuracy.
- **Synthetic only:** generated distributions do not reflect real production traffic.
- **JSON-escaped currency symbols:** `extract_monetary_figures()` operates on decoded
  strings and does not decode `\uXXXX` JSON escapes (0% recall on `money_json_escaped`).
- **English-centric context keywords:** default context keywords for SSN, routing
  numbers, and Aadhaar are English; non-English deployments need `context_keywords`.
- **Structured identifiers only:** does not cover free-text PII such as person names,
  street addresses, or medical notes.

## Reproduce

```bash
python evaluation/run_accuracy.py --check-baseline evaluation/baseline.json
```
