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
| `high_entropy_secret` | 97.51% | 100.00% | 98.74% | 51 | 0 |
| `aadhaar` | 100.00% | 100.00% | 100.00% | 0 | 0 |
| `aadhaar_vid` | 80.00% | 100.00% | 88.89% | 500 | 0 |
| `money` | 100.00% | 94.50% | 97.17% | 0 | 110 |

## Sample false positives and false negatives (masked)

### `high_entropy_secret`

False positives (up to 5):
- `[9ccea1d91a83de4c] 2026-12-07T14:22:10Z INFO worker req=REQ-8123 secr***[39 chars] status=ok`
- `[000f93dc83b2d107] 2026-12-07T14:22:10Z INFO worker req=REQ-6384 secr***[39 chars] status=ok`
- `[a974c0bbbfa3c240] 2026-12-07T14:22:10Z INFO worker req=REQ-9097 secr***[39 chars] status=ok`
- `[c896df52d81ab95a] 2026-12-07T14:22:10Z INFO worker req=REQ-5837 secr***[39 chars] status=ok`
- `[9aa74d7c5b6e9518] 2026-12-07T14:22:10Z INFO worker req=REQ-9973 secr***[39 chars] status=ok`

### `aadhaar_vid`

False positives (up to 5):
- `[VID: 1555963541977] 2026-12-07T14:22:10Z INFO worker req=REQ-2928 id=VID: ************7127 status=ok`
- `[VID: 0218421950391] 2026-12-07T14:22:10Z INFO worker req=REQ-6577 id=VID: ************1250 status=ok`
- `[VID: 0008053083803] Agent reply for ticket T-5205: please review VID: ************3654 before closing.`
- `[VID: 0212846114164] Agent reply for ticket T-7513: please review VID: ************4926 before closing.`
- `[VID: 1704425583783] Agent reply for ticket T-8009: please review VID: ************3836 before closing.`

### `money`

False negatives (up to 5):
- `[£19,593.81] {"event": "dispute_check", "req": "REQ-1000", "amount": "\u00a319,593.81"}`
- `[£70,145.65] {"event": "dispute_check", "req": "REQ-5563", "amount": "\u00a370,145.65"}`
- `[£63,170.44] {"event": "dispute_check", "req": "REQ-1626", "amount": "\u00a363,170.44"}`
- `[£66,494.27] {"event": "dispute_check", "req": "REQ-8986", "amount": "\u00a366,494.27"}`
- `[£34,194.13] {"event": "dispute_check", "req": "REQ-3586", "amount": "\u00a334,194.13"}`

## How the corpus is built

- Positives use independent first-principles check-digit generators (Luhn, Verhoeff,
  ABA 3-7-1), all supported formatting variants (spaces, dashes, dots, currency symbols,
  ISO codes), and required context keywords where detectors enforce context gating.
- Hard negatives include checksum-invalid lookalikes, IDs, dates, timestamps, decimals,
  order numbers, already-masked values, and checksum-valid numbers placed next to
  non-context words.
- Values are embedded in JSON payloads, chat replies, and log lines.

## Limits

- **Synthetic only:** generated distributions do not reflect real production traffic.
- **English-centric context keywords:** default context keywords for SSN, routing
  numbers, and Aadhaar are English; non-English deployments need `context_keywords`.
- **Structured identifiers only:** does not cover free-text PII such as person names,
  street addresses, or medical notes.

## Reproduce

```bash
python evaluation/run_accuracy.py --check-baseline evaluation/baseline.json
```
