# Performance Benchmarks

Measured with `benchmarks/run_benchmarks.py` using `time.perf_counter()` on GitHub Actions `ubuntu-latest` (CI run `48145548636`).

## Environment

- Python: `3.12.16`
- OS: `Linux 7.0.0-1018-aws (x86_64)`
- CPU: `Intel(R) Xeon(R) 6975P-C`
- CPU count: `4`

## 1a. Tool span scaling (`default_registry()`)

| Tool spans | Runs | Total median (ms) | Total p95 (ms) | Overhead/span median (ms) | Overhead/span p95 (ms) |
|---:|---:|---:|---:|---:|---:|
| 100 | 9 | 15.891 | 22.306 | 0.1589 | 0.2231 |
| 1,000 | 5 | 157.723 | 171.247 | 0.1577 | 0.1712 |
| 10,000 | 3 | 1621.142 | 1625.940 | 0.1621 | 0.1626 |

## 1b. Agent roll-up scaling (`agent > llm(tokens) + tool`, agent rolled-up)

| Total spans | Runs | Total median (ms) | Total p95 (ms) | Overhead/span median (ms) | Overhead/span p95 (ms) |
|---:|---:|---:|---:|---:|---:|
| 100 | 9 | 10.065 | 11.471 | 0.1007 | 0.1147 |
| 1,000 | 5 | 98.447 | 105.607 | 0.0984 | 0.1056 |
| 10,000 | 3 | 1055.122 | 1065.809 | 0.1055 | 0.1066 |

## 2. Gate latency (single-span run)

| Gate | Runs | Median (ms) | p95 (ms) |
|---|---:|---:|---:|
| input (set_input) | 50 | 0.0381 | 0.0557 |
| pre-execution (span open) | 50 | 0.0612 | 0.1309 |
| span (span close) | 50 | 0.0669 | 0.0817 |
| output (finalize) | 50 | 0.1401 | 0.2080 |

## 3. Detector throughput (realistic synthetic text)

| Detector | Size | Runs | Median (ms) | p95 (ms) | Throughput (MB/s) |
|---|---|---:|---:|---:|---:|
| `find_pii` | 1 KB | 30 | 0.1501 | 0.1627 | 6.50 |
| `find_pci` | 1 KB | 30 | 0.0722 | 0.0819 | 13.53 |
| `extract_monetary_figures` | 1 KB | 30 | 0.1135 | 0.1278 | 8.60 |
| `find_pii` | 10 KB | 15 | 1.4891 | 1.5281 | 6.56 |
| `find_pci` | 10 KB | 15 | 0.7191 | 0.7296 | 13.58 |
| `extract_monetary_figures` | 10 KB | 15 | 1.1014 | 1.1185 | 8.87 |
| `find_pii` | 100 KB | 7 | 14.8574 | 14.9205 | 6.57 |
| `find_pci` | 100 KB | 7 | 7.1938 | 7.2288 | 13.58 |
| `extract_monetary_figures` | 100 KB | 7 | 10.9953 | 11.2385 | 8.88 |

## 4. Policy fingerprint cost

| Operation | Runs | Median (ms) | p95 (ms) |
|---|---:|---:|---:|
| `registry.policy() first call (cold)` | 50 | 0.1149 | 0.1312 |
| `registry.policy() subsequent call (cached)` | 50 | 0.0002 | 0.0003 |

## Reproduce

```bash
python benchmarks/run_benchmarks.py --json out/benchmarks.json --max-scaling-ratio 3.0
```

## Scaling note

Detector throughput (`find_pii`, `find_pci`, `extract_monetary_figures` from 1 KB to 100 KB) and
both session scaling scenarios (`default_registry()` from 100 to 10,000 spans) scale linearly:
`1.02x` (10,000 vs 100 spans) for tool spans and `1.05x` for agent roll-up spans (CI enforces a
`<= 3.0x` ceiling on both). Incremental tracking falls back to full recomputation only when spans
are recorded out of `start_ns` order, reference unknown or duplicate parents/ids, or when
`trajectory.spans` or span fields are mutated directly outside `SpanScope` / `EvaluationSession`.
