"""Reproducible performance benchmarks for agent-invariant-eval.

Measures:
1. Overhead per span with default_registry() at 100, 1,000, and 10,000 tool spans.
2. Per-gate latency: input, pre-execution (span open), span (span close), and output.
3. Detector throughput (find_pii, find_pci, extract_monetary_figures) on 1 KB, 10 KB, and 100 KB
   of realistic synthetic text.
4. Policy fingerprint cost: first call vs cached call.

Usage:
    python benchmarks/run_benchmarks.py [--json out/benchmarks.json] [--markdown out/benchmarks.md]
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from agent_eval import EvaluationSession, default_registry
from agent_eval.invariants.compliance import (
    extract_monetary_figures,
    find_pci,
    find_pii,
)


def _cpu_model() -> str:
    if sys.platform == "linux":
        try:
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
        except OSError:
            pass
    if sys.platform == "darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if out:
                return out
        except Exception:
            pass
    return platform.processor() or platform.machine() or "unknown"


def _p95(samples: list[float]) -> float:
    if not samples:
        return 0.0
    ordered = sorted(samples)
    idx = max(0, math.ceil(0.95 * len(ordered)) - 1)
    return ordered[idx]


def _stats_ms(samples_s: list[float]) -> dict[str, float]:
    ms = [s * 1000.0 for s in samples_s]
    return {
        "median_ms": round(statistics.median(ms), 4),
        "p95_ms": round(_p95(ms), 4),
        "runs": len(samples_s),
    }


def _synthetic_text(target_bytes: int) -> str:
    chunk = (
        "Order TXN-88412 processed on 2026-12-07 at 14:22:10 UTC for customer account ACC-9012. "
        "Ledger lookup returned subtotal $148.50, tax $11.88, shipping $9.95, total $170.33 USD. "
        "Status: settled. Support ref #44812. Retry count: 0. Latency: 42ms. "
        "Note: customer asked for confirmation of receipt and standard 30 day policy.\n"
    )
    repeats = max(1, math.ceil(target_bytes / len(chunk.encode("utf-8"))))
    return (chunk * repeats)[:target_bytes]


def bench_span_scaling() -> list[dict[str, Any]]:
    """Measure total and per-span overhead with default_registry() at 100, 1,000, and 10,000."""
    results: list[dict[str, Any]] = []
    configs = [(100, 9), (1_000, 5), (10_000, 3)]
    for count, reps in configs:
        reg = default_registry(max_latency_ms=3_600_000, max_tokens=10_000_000)
        totals: list[float] = []
        for _ in range(reps):
            t0 = time.perf_counter()
            with EvaluationSession("bench", invariants=reg, enforce=True) as session:
                session.set_input({"message": "Check order TXN-1001"})
                for i in range(count):
                    with session.tool(f"ledger.step_{i % 5}", input={"idx": i}) as call:
                        call.set_output({"amount": 42.50, "ok": True})
                session.set_output("Confirmed amount $42.50.")
            totals.append(time.perf_counter() - t0)
        st = _stats_ms(totals)
        per_span_med = st["median_ms"] / count
        per_span_p95 = st["p95_ms"] / count
        results.append(
            {
                "spans": count,
                "runs": reps,
                "total_median_ms": round(st["median_ms"], 3),
                "total_p95_ms": round(st["p95_ms"], 3),
                "per_span_median_ms": round(per_span_med, 4),
                "per_span_p95_ms": round(per_span_p95, 4),
            }
        )
    return results


def bench_agent_rollup_scaling() -> list[dict[str, Any]]:
    """Measure overhead at 100, 1,000, and 10,000 spans with agent(llm + tool) token roll-up."""
    results: list[dict[str, Any]] = []
    configs = [(100, 9), (1_000, 5), (10_000, 3)]
    for count, reps in configs:
        reg = default_registry(max_latency_ms=3_600_000, max_tokens=50_000_000)
        groups = count // 3
        remainder = count % 3
        totals: list[float] = []
        for _ in range(reps):
            t0 = time.perf_counter()
            with EvaluationSession("bench_rollup", invariants=reg, enforce=True) as session:
                session.set_input({"message": "Check order TXN-1001"})
                for i in range(groups):
                    with session.agent("worker") as ag:
                        with session.llm("model-a") as llm:
                            llm.set_tokens(input_tokens=500, output_tokens=50)
                        with session.tool(f"ledger.step_{i % 5}", input={"idx": i}) as call:
                            call.set_output({"amount": 42.50, "ok": True})
                        ag.set_tokens(input_tokens=500, output_tokens=50)
                for i in range(remainder):
                    with session.tool(f"ledger.tail_{i}", input={"idx": i}) as call:
                        call.set_output({"amount": 42.50, "ok": True})
                session.set_output("Confirmed amount $42.50.")
            totals.append(time.perf_counter() - t0)
        st = _stats_ms(totals)
        per_span_med = st["median_ms"] / count
        per_span_p95 = st["p95_ms"] / count
        results.append(
            {
                "spans": count,
                "runs": reps,
                "total_median_ms": round(st["median_ms"], 3),
                "total_p95_ms": round(st["p95_ms"], 3),
                "per_span_median_ms": round(per_span_med, 4),
                "per_span_p95_ms": round(per_span_p95, 4),
            }
        )
    return results


def bench_gates() -> list[dict[str, Any]]:
    """Measure each gate stage individually: input, pre-execution, span close, and output."""
    reg = default_registry(max_latency_ms=60_000, max_tokens=1_000_000)
    reps = 50
    input_times: list[float] = []
    pre_exec_times: list[float] = []
    span_close_times: list[float] = []
    output_times: list[float] = []

    for _ in range(reps):
        session = EvaluationSession("gate-bench", invariants=reg, enforce=True)

        t0 = time.perf_counter()
        session.set_input({"message": "Refund order TXN-1001 for $42.50"})
        input_times.append(time.perf_counter() - t0)

        scope = session.tool("ledger.get", input={"id": "TXN-1001"})
        t0 = time.perf_counter()
        call = scope.__enter__()
        pre_exec_times.append(time.perf_counter() - t0)

        call.set_output({"amount": 42.50, "status": "settled"})
        t0 = time.perf_counter()
        scope.__exit__(None, None, None)
        span_close_times.append(time.perf_counter() - t0)

        session.set_output("A refund of $42.50 has been processed.")
        t0 = time.perf_counter()
        session.finalize()
        output_times.append(time.perf_counter() - t0)

    return [
        {"gate": "input (set_input)", **_stats_ms(input_times)},
        {"gate": "pre-execution (span open)", **_stats_ms(pre_exec_times)},
        {"gate": "span (span close)", **_stats_ms(span_close_times)},
        {"gate": "output (finalize)", **_stats_ms(output_times)},
    ]


def bench_detectors() -> list[dict[str, Any]]:
    """Measure find_pii, find_pci, and extract_monetary_figures on 1 KB, 10 KB, and 100 KB."""
    sizes = [(1_024, "1 KB", 30), (10_240, "10 KB", 15), (102_400, "100 KB", 7)]
    detectors = [
        ("find_pii", find_pii),
        ("find_pci", find_pci),
        ("extract_monetary_figures", extract_monetary_figures),
    ]
    rows: list[dict[str, Any]] = []
    for nbytes, label, reps in sizes:
        text = _synthetic_text(nbytes)
        mb = nbytes / (1024.0 * 1024.0)
        for name, fn in detectors:
            samples: list[float] = []
            for _ in range(reps):
                t0 = time.perf_counter()
                fn(text)
                samples.append(time.perf_counter() - t0)
            st = _stats_ms(samples)
            med_s = statistics.median(samples)
            mb_per_s = mb / med_s if med_s > 0 else 0.0
            rows.append(
                {
                    "detector": name,
                    "size": label,
                    "bytes": nbytes,
                    "runs": reps,
                    "median_ms": st["median_ms"],
                    "p95_ms": st["p95_ms"],
                    "throughput_mb_s": round(mb_per_s, 2),
                }
            )
    return rows


def bench_policy_fingerprint() -> list[dict[str, Any]]:
    """Measure policy fingerprint cost: first call (cold) vs cached call."""
    reps = 50
    cold: list[float] = []
    cached: list[float] = []
    for _ in range(reps):
        reg = default_registry()
        t0 = time.perf_counter()
        reg.policy()
        cold.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        reg.policy()
        cached.append(time.perf_counter() - t0)

    return [
        {"operation": "registry.policy() first call (cold)", **_stats_ms(cold)},
        {"operation": "registry.policy() subsequent call (cached)", **_stats_ms(cached)},
    ]


def render_markdown(data: dict[str, Any]) -> str:
    env = data["environment"]
    lines = [
        "# Performance Benchmarks",
        "",
        "Measured with `benchmarks/run_benchmarks.py` using `time.perf_counter()`.",
        "",
        "## Environment",
        "",
        f"- Python: `{env['python']}`",
        f"- OS: `{env['os']}`",
        f"- CPU: `{env['cpu']}`",
        f"- CPU count: `{env['cpu_count']}`",
        "",
        "## 1a. Tool span scaling (`default_registry()`)",
        "",
        "| Tool spans | Runs | Total median (ms) | Total p95 (ms) "
        "| Overhead/span median (ms) | Overhead/span p95 (ms) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in data["span_scaling"]:
        lines.append(
            f"| {r['spans']:,} | {r['runs']} | {r['total_median_ms']:.3f} | "
            f"{r['total_p95_ms']:.3f} | {r['per_span_median_ms']:.4f} "
            f"| {r['per_span_p95_ms']:.4f} |"
        )
    lines += [
        "",
        "## 1b. Agent roll-up scaling (`agent > llm(tokens) + tool`, agent rolled-up)",
        "",
        "| Total spans | Runs | Total median (ms) | Total p95 (ms) "
        "| Overhead/span median (ms) | Overhead/span p95 (ms) |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for r in data["agent_rollup_scaling"]:
        lines.append(
            f"| {r['spans']:,} | {r['runs']} | {r['total_median_ms']:.3f} | "
            f"{r['total_p95_ms']:.3f} | {r['per_span_median_ms']:.4f} "
            f"| {r['per_span_p95_ms']:.4f} |"
        )
    lines += [
        "",
        "## 2. Gate latency (single-span run)",
        "",
        "| Gate | Runs | Median (ms) | p95 (ms) |",
        "|---|---:|---:|---:|",
    ]
    for r in data["gates"]:
        lines.append(f"| {r['gate']} | {r['runs']} | {r['median_ms']:.4f} | {r['p95_ms']:.4f} |")
    lines += [
        "",
        "## 3. Detector throughput (realistic synthetic text)",
        "",
        "| Detector | Size | Runs | Median (ms) | p95 (ms) | Throughput (MB/s) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in data["detectors"]:
        lines.append(
            f"| `{r['detector']}` | {r['size']} | {r['runs']} | "
            f"{r['median_ms']:.4f} | {r['p95_ms']:.4f} | {r['throughput_mb_s']:.2f} |"
        )
    lines += [
        "",
        "## 4. Policy fingerprint cost",
        "",
        "| Operation | Runs | Median (ms) | p95 (ms) |",
        "|---|---:|---:|---:|",
    ]
    for r in data["policy_fingerprint"]:
        lines.append(
            f"| `{r['operation']}` | {r['runs']} | {r['median_ms']:.4f} | {r['p95_ms']:.4f} |"
        )
    lines += [
        "",
        "## Reproduce",
        "",
        "```bash",
        "python benchmarks/run_benchmarks.py --json out/benchmarks.json",
        "```",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run agent-invariant-eval performance benchmarks."
    )
    parser.add_argument(
        "--json", type=Path, default=None, help="Optional path to write JSON output"
    )
    parser.add_argument(
        "--markdown", type=Path, default=None, help="Optional path to write Markdown output"
    )
    parser.add_argument(
        "--max-scaling-ratio",
        type=float,
        default=None,
        help="Fail if per-span median at 10,000 spans exceeds this multiple of 100 spans",
    )
    args = parser.parse_args()

    env = {
        "python": platform.python_version(),
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "cpu": _cpu_model(),
        "cpu_count": os.cpu_count() or 0,
    }
    data: dict[str, Any] = {
        "environment": env,
        "span_scaling": bench_span_scaling(),
        "agent_rollup_scaling": bench_agent_rollup_scaling(),
        "gates": bench_gates(),
        "detectors": bench_detectors(),
        "policy_fingerprint": bench_policy_fingerprint(),
    }
    md = render_markdown(data)
    print(md)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.parent.mkdir(parents=True, exist_ok=True)
        args.markdown.write_text(md, encoding="utf-8")

    if args.max_scaling_ratio is not None:
        for label, key in [
            ("tool spans", "span_scaling"),
            ("agent roll-up", "agent_rollup_scaling"),
        ]:
            by_n = {row["spans"]: row["per_span_median_ms"] for row in data[key]}
            ratio = by_n[10_000] / by_n[100]
            print(
                f"Scaling ratio [{label}] (10,000 / 100 per-span median): {ratio:.2f}x "
                f"(limit {args.max_scaling_ratio:.2f}x)"
            )
            if ratio > args.max_scaling_ratio:
                raise SystemExit(
                    f"Non-linear span scaling [{label}]: "
                    f"{ratio:.2f}x > {args.max_scaling_ratio:.2f}x"
                )


if __name__ == "__main__":
    main()
