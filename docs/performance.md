# Performance Benchmarks

Measured with `benchmarks/run_benchmarks.py` using `time.perf_counter()` on GitHub Actions `ubuntu-latest` (CI run `48108241599`).

## Environment

- Python: `3.12.16`
- OS: `Linux 7.0.0-1020-azure (x86_64)`
- CPU: `AMD EPYC 7763 64-Core Processor`
- CPU count: `4`

## 1. Span scaling (`default_registry()`)

| Tool spans | Runs | Total median (ms) | Total p95 (ms) | Overhead/span median (ms) | Overhead/span p95 (ms) |
|---:|---:|---:|---:|---:|---:|
| 100 | 9 | 53.774 | 60.094 | 0.5377 | 0.6009 |
| 1,000 | 5 | 2840.222 | 2850.936 | 2.8402 | 2.8509 |
| 10,000 | 2 | 305232.446 | 318693.713 | 30.5232 | 31.8694 |

## 2. Gate latency (single-span run)

| Gate | Runs | Median (ms) | p95 (ms) |
|---|---:|---:|---:|
| input (set_input) | 50 | 0.0663 | 0.1143 |
| pre-execution (span open) | 50 | 0.1079 | 0.1959 |
| span (span close) | 50 | 0.1236 | 0.1461 |
| output (finalize) | 50 | 0.2376 | 0.3292 |

## 3. Detector throughput (realistic synthetic text)

| Detector | Size | Runs | Median (ms) | p95 (ms) | Throughput (MB/s) |
|---|---|---:|---:|---:|---:|
| `find_pii` | 1 KB | 30 | 0.2337 | 0.2525 | 4.18 |
| `find_pci` | 1 KB | 30 | 0.1022 | 0.1300 | 9.56 |
| `extract_monetary_figures` | 1 KB | 30 | 0.1462 | 0.1585 | 6.68 |
| `find_pii` | 10 KB | 15 | 2.3657 | 2.9963 | 4.13 |
| `find_pci` | 10 KB | 15 | 1.0667 | 1.0827 | 9.16 |
| `extract_monetary_figures` | 10 KB | 15 | 1.4379 | 1.4937 | 6.79 |
| `find_pii` | 100 KB | 7 | 23.9744 | 24.1634 | 4.07 |
| `find_pci` | 100 KB | 7 | 10.2065 | 10.2222 | 9.57 |
| `extract_monetary_figures` | 100 KB | 7 | 14.7691 | 15.0541 | 6.61 |

## 4. Policy fingerprint cost

| Operation | Runs | Median (ms) | p95 (ms) |
|---|---:|---:|---:|
| `registry.policy() first call (cold)` | 50 | 0.1836 | 0.2184 |
| `registry.policy() subsequent call (cached)` | 50 | 0.0002 | 0.0005 |

## Reproduce

```bash
python benchmarks/run_benchmarks.py --json out/benchmarks.json
```

## Scaling note

Detector throughput (`find_pii`, `find_pci`, `extract_monetary_figures`) scales linearly with input
size from 1 KB to 100 KB. Session span overhead with `default_registry()` is quadratic (O(N^2)
total, O(N) per span) because structural invariants (`valid_span_dag`, `no_routing_loops`,
`no_context_bloat`, `sla_bounds`) walk the full span list at every span boundary.
