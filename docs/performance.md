# Performance Benchmarks

Measured with `benchmarks/run_benchmarks.py` using `time.perf_counter()`.

## Environment

- Python: `3.12.13`
- OS: `Darwin 27.0.0 (arm64)`
- CPU: `Apple M5 Pro`
- CPU count: `18`

## 1. Span scaling (`default_registry()`)

| Tool spans | Runs | Total median (ms) | Total p95 (ms) | Overhead/span median (ms) | Overhead/span p95 (ms) |
|---:|---:|---:|---:|---:|---:|
| 100 | 9 | 13.553 | 16.044 | 0.1355 | 0.1604 |
| 1,000 | 5 | 831.926 | 837.498 | 0.8319 | 0.8375 |
| 10,000 | 2 | 94423.375 | 96041.465 | 9.4423 | 9.6041 |

## 2. Gate latency (single-span run)

| Gate | Runs | Median (ms) | p95 (ms) |
|---|---:|---:|---:|
| input (set_input) | 50 | 0.0153 | 0.0267 |
| pre-execution (span open) | 50 | 0.0231 | 0.0586 |
| span (span close) | 50 | 0.0262 | 0.0340 |
| output (finalize) | 50 | 0.0563 | 0.0864 |

## 3. Detector throughput (realistic synthetic text)

| Detector | Size | Runs | Median (ms) | p95 (ms) | Throughput (MB/s) |
|---|---|---:|---:|---:|---:|
| `find_pii` | 1 KB | 30 | 0.0756 | 0.0845 | 12.91 |
| `find_pci` | 1 KB | 30 | 0.0350 | 0.0430 | 27.87 |
| `extract_monetary_figures` | 1 KB | 30 | 0.0721 | 0.0831 | 13.55 |
| `find_pii` | 10 KB | 15 | 0.7710 | 0.7946 | 12.67 |
| `find_pci` | 10 KB | 15 | 0.3203 | 0.3472 | 30.49 |
| `extract_monetary_figures` | 10 KB | 15 | 0.6804 | 0.7470 | 14.35 |
| `find_pii` | 100 KB | 7 | 7.8674 | 8.1125 | 12.41 |
| `find_pci` | 100 KB | 7 | 3.2017 | 3.3400 | 30.50 |
| `extract_monetary_figures` | 100 KB | 7 | 6.8497 | 6.9298 | 14.26 |

## 4. Policy fingerprint cost

| Operation | Runs | Median (ms) | p95 (ms) |
|---|---:|---:|---:|
| `registry.policy() first call (cold)` | 50 | 0.0595 | 0.0804 |
| `registry.policy() subsequent call (cached)` | 50 | 0.0000 | 0.0002 |

## Reproduce

```bash
python benchmarks/run_benchmarks.py --json out/benchmarks.json
```

## Scaling note

Detector throughput (`find_pii`, `find_pci`, `extract_monetary_figures`) scales linearly with input
size from 1 KB to 100 KB. Session span overhead with `default_registry()` is quadratic ($O(N^2)$
total, $O(N)$ per span) because structural invariants (`valid_span_dag`, `no_routing_loops`,
`no_context_bloat`, `sla_bounds`) walk the full span list at every span boundary.

