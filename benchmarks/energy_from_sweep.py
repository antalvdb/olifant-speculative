#!/usr/bin/env python3
"""
Derive per-block energy figures from a benchmark sweep CSV + powermetrics log.

The sweep must have been run with powermetrics logging in parallel:

    sudo powermetrics --samplers cpu_power,gpu_power,ane_power \\
        -i 1000 -f text > /tmp/olifant_power.txt

and with a BenchmarkRunner that records a `timestamp` column (wall-clock
time.time() at generation start). Each (strategy, task, k) block is mapped to
its time window [first_start, last_start + last_wall]; the mean power over
that window and the tokens generated give J/100tok — the same metric as
measure_energy_full.py, but derived from the throughput sweep itself so both
tables come from a single run under identical conditions.

Usage:
    python benchmarks/energy_from_sweep.py \\
        --sweep-csv results/results_kv.csv \\
        --power-log /tmp/olifant_power.txt \\
        --output results/energy_kv.csv
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

FIELDNAMES = [
    "strategy", "task", "k",
    "n_prompts", "n_tokens",
    "tokens_per_second", "acceptance_rate",
    "mean_power_w", "energy_joules", "joules_per_100_tokens",
]

_TS_RE = re.compile(r"\*\*\* Sampled system activity \((.+?)\) \(")
_POWER_RE = re.compile(r"Combined Power \(CPU \+ GPU \+ ANE\):\s*([\d.]+)\s*mW")


def parse_power_log(path: Path) -> list[tuple[float, float]]:
    """Return [(unix_timestamp, watts)] from a powermetrics text log."""
    samples: list[tuple[float, float]] = []
    current_ts: float | None = None
    with open(path, errors="replace") as fh:
        for line in fh:
            m = _TS_RE.search(line)
            if m:
                try:
                    current_ts = datetime.strptime(
                        m.group(1), "%a %b %d %H:%M:%S %Y %z"
                    ).timestamp()
                except ValueError:
                    current_ts = None
                continue
            m = _POWER_RE.search(line)
            if m and current_ts is not None:
                samples.append((current_ts, float(m.group(1)) / 1000.0))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-csv", required=True)
    parser.add_argument("--power-log", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    samples = parse_power_log(Path(args.power_log))
    if not samples:
        print("No power samples parsed — is the log a `-f text` powermetrics log?",
              file=sys.stderr)
        sys.exit(1)
    print(f"{len(samples)} power samples "
          f"({datetime.fromtimestamp(samples[0][0])} … "
          f"{datetime.fromtimestamp(samples[-1][0])})")

    blocks: dict[tuple[str, str, str], list[dict]] = defaultdict(list)
    with open(args.sweep_csv, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if not row.get("timestamp"):
                print(f"Row without timestamp ({row['strategy']}/{row['task']}/k={row['k']}) "
                      "— sweep predates timestamp support?", file=sys.stderr)
                sys.exit(1)
            blocks[(row["strategy"], row["task"], row["k"])].append(row)

    out_rows: list[dict] = []
    for (strategy, task, k), rows in sorted(blocks.items()):
        rows.sort(key=lambda r: float(r["timestamp"]))
        t_start = float(rows[0]["timestamp"])
        t_end = float(rows[-1]["timestamp"]) + float(rows[-1]["wall_time_seconds"])
        window = [w for ts, w in samples if t_start <= ts <= t_end]
        if len(window) < 10:
            print(f"WARNING: only {len(window)} power samples cover "
                  f"{strategy}/{task}/k={k} — skipping", file=sys.stderr)
            continue
        mean_w = sum(window) / len(window)
        wall = t_end - t_start
        n_tokens = sum(int(r["n_tokens_generated"]) for r in rows)
        gen_seconds = sum(float(r["wall_time_seconds"]) for r in rows)
        energy_j = mean_w * wall
        out_rows.append({
            "strategy": strategy,
            "task": task,
            "k": k,
            "n_prompts": len(rows),
            "n_tokens": n_tokens,
            "tokens_per_second": round(n_tokens / gen_seconds, 3) if gen_seconds else 0.0,
            "acceptance_rate": round(
                sum(float(r["acceptance_rate"]) for r in rows) / len(rows), 4),
            "mean_power_w": round(mean_w, 2),
            "energy_joules": round(energy_j, 2),
            "joules_per_100_tokens": round(energy_j / n_tokens * 100, 3) if n_tokens else 0.0,
        })

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"Wrote {len(out_rows)} blocks to {output_path}")

    plain_j = {(r["task"], r["k"]): r["joules_per_100_tokens"]
               for r in out_rows if r["strategy"] == "plain"}
    print(f"\n{'Strategy':<18} {'Task':<14} {'k':>3}  {'tps':>6}  {'W':>6}  {'J/100tok':>9}")
    print("-" * 70)
    for r in out_rows:
        base = plain_j.get((r["task"], r["k"]))
        ratio = f"  ({base / r['joules_per_100_tokens']:.2f}x)" \
            if base and r["strategy"] != "plain" else ""
        print(f"{r['strategy']:<18} {r['task']:<14} {r['k']:>3}  "
              f"{r['tokens_per_second']:>6.2f}  {r['mean_power_w']:>6.1f}  "
              f"{r['joules_per_100_tokens']:>9.1f}{ratio}")


if __name__ == "__main__":
    main()
