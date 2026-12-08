# Performance Benchmarks

Measured with `benchmarks/run_benchmarks.py` using `time.perf_counter()` on GitHub Actions `ubuntu-latest` (CI run `48133280577`).

## Environment

- Python: `3.12.16`
- OS: `Linux 7.0.0-1020-azure (x86_64)`
- CPU: `AMD EPYC 7763 64-Core Processor`
- CPU count: `4`

## 1. Span scaling (`default_registry()`)

| Tool spans | Runs | Total median (ms) | Total p95 (ms) | Overhead/span median (ms) | Overhead/span p95 (ms) |
|---:|---:|---:|---:|---:|---:|
| 100 | 9 | 27.990 | 32.804 | 0.2799 | 0.3280 |
| 1,000 | 5 | 287.725 | 298.524 | 0.2877 | 0.2985 |
| 10,000 | 2 | 2836.847 | 2846.835 | 0.2837 | 0.2847 |

## 2. Gate latency (single-span run)

| Gate | Runs | Median (ms) | p95 (ms) |
|---|---:|---:|---:|
| input (set_input) | 50 | 0.0689 | 0.0873 |
| pre-execution (span open) | 50 | 0.1066 | 0.2126 |
| span (span close) | 50 | 0.1190 | 0.1400 |
| output (finalize) | 50 | 0.2347 | 0.3235 |

## 3. Detector throughput (realistic synthetic text)

| Detector | Size | Runs | Median (ms) | p95 (ms) | Throughput (MB/s) |
|---|---|---:|---:|---:|---:|
| `find_pii` | 1 KB | 30 | 0.2374 | 0.2582 | 4.11 |
| `find_pci` | 1 KB | 30 | 0.1148 | 0.1229 | 8.51 |
| `extract_monetary_figures` | 1 KB | 30 | 0.1525 | 0.1706 | 6.40 |
| `find_pii` | 10 KB | 15 | 2.4947 | 2.5691 | 3.91 |
| `find_pci` | 10 KB | 15 | 1.1431 | 1.1710 | 8.54 |
| `extract_monetary_figures` | 10 KB | 15 | 1.4745 | 1.5635 | 6.62 |
| `find_pii` | 100 KB | 7 | 23.7193 | 31.3949 | 4.12 |
| `find_pci` | 100 KB | 7 | 10.4577 | 10.5012 | 9.34 |
| `extract_monetary_figures` | 100 KB | 7 | 14.6083 | 14.7874 | 6.68 |

## 4. Policy fingerprint cost

| Operation | Runs | Median (ms) | p95 (ms) |
|---|---:|---:|---:|
| `registry.policy() first call (cold)` | 50 | 0.1838 | 0.2150 |
| `registry.policy() subsequent call (cached)` | 50 | 0.0002 | 0.0004 |

## Reproduce

```bash
python benchmarks/run_benchmarks.py --json out/benchmarks.json --max-scaling-ratio 3.0
```

## Scaling note

Both detector throughput (`find_pii`, `find_pci`, `extract_monetary_figures` from 1 KB to 100 KB)
and session span overhead with `default_registry()` (100 to 10,000 spans) scale linearly. At
10,000 spans, median overhead per span is `0.2837 ms`, a `1.01x` ratio versus `0.2799 ms` at 100
spans (CI enforces a `<= 3.0x` ceiling).
