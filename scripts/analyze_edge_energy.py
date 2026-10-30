"""Energy per output token for the edge-drafter conditions (run_edge_energy.sh).

Each row of results/edge_study/step1_<label>.jsonl has wall-clock t_start and
t_end; the powermetrics samples in that window give its mean CPU+GPU+ANE power,
and power times wall time its energy. Idle power (model loaded, no requests) is
the mean over the idle windows the runner recorded, so we report both total
energy and dynamic energy (above idle). With injected RTT the server idles in
the gaps: total energy charges the session for that idle time, dynamic energy
does not.

    python scripts/analyze_edge_energy.py --label energy-20261030 --power-log /tmp/edge_power.txt
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "benchmarks"))

from energy_from_sweep import _TS_RE  # noqa: E402

COMPONENTS = {"combined": "Combined Power (CPU + GPU + ANE):", "gpu": "GPU Power:", "cpu": "CPU Power:"}

TASKS = ["general_text", "legal", "rewrite", "correct_en", "correct_nl"]


def parse_power_log(path, component):
    """[(unix time, watts)] of one powermetrics component."""
    from datetime import datetime

    key, samples, ts = COMPONENTS[component], [], None
    for line in open(path, errors="replace"):
        m = _TS_RE.search(line)
        if m:
            ts = datetime.strptime(m.group(1), "%a %b %d %H:%M:%S %Y %z").timestamp()
        elif line.startswith(key) and ts is not None:
            samples.append((ts, float(line[len(key):].split()[0]) / 1000))
    return samples


def window_power(samples, t0, t1):
    # A sample is stamped (to the second) at the end of its 1 s interval.
    w = [p for ts, p in samples if t0 < ts <= t1 + 1.0]
    return sum(w) / len(w) if w else None


def busy_windows(path, limit):
    """Times when competing background jobs used more than `limit` % CPU."""
    if not path.exists():
        return []
    return [int(t) for t, c in (l.split() for l in path.open()) if float(c) > limit]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--power-log", required=True)
    ap.add_argument("--component", choices=list(COMPONENTS), default="gpu",
                    help="gpu (default): the verifier's own work, unaffected by CPU-bound "
                         "background jobs; combined: CPU+GPU+ANE")
    ap.add_argument("--busy-cpu", type=float, default=None,
                    help="drop rows during which competing jobs exceeded this %% CPU "
                         "(default: 50 for combined/cpu, no dropping for gpu)")
    args = ap.parse_args()
    if args.busy_cpu is None:
        args.busy_cpu = float("inf") if args.component == "gpu" else 50

    samples = parse_power_log(args.power_log, args.component)
    rows = [json.loads(l) for l in (ROOT / "results" / "edge_study" / f"step1_{args.label}.jsonl").open()]
    idle_w = []
    for l in (ROOT / "logs" / f"edge_energy_{args.label}.idle").open():
        t0, t1 = map(int, l.split())
        idle_w.append(window_power(samples, t0, t1))
    idle = sum(idle_w) / len(idle_w)
    busy = busy_windows(ROOT / "logs" / f"edge_interference_{args.label}.log", args.busy_cpu)

    agg = defaultdict(lambda: defaultdict(float))
    dropped = 0
    for r in rows:
        if any(r["t_start"] - 10 <= t <= r["t_end"] for t in busy):
            dropped += 1
            continue
        w = window_power(samples, r["t_start"], r["t_end"])
        if w is None:
            dropped += 1
            continue
        for task in (r["task"],):
            a = agg[(r["condition"], task)]
            a["tokens"] += r["n_tokens"]
            a["wall"] += r["wall"]
            a["joules"] += w * r["wall"]
            a["dynamic"] += (w - idle) * r["wall"]
            a["prompts"] += 1

    print(f"{args.component} power: {len(samples)} samples; idle power {idle:.2f} W "
          f"(windows {', '.join(f'{x:.2f}' for x in idle_w)}); "
          f"{len(rows)} rows, {dropped} dropped (background load or no samples)\n")
    conds = list(dict.fromkeys(r["condition"] for r in rows))
    for c in conds:  # 'all': unweighted mean over the five tasks, if all are present
        per = [agg[(c, t)] for t in TASKS if (c, t) in agg]
        if len(per) == len(TASKS):
            agg[(c, "all")] = {m: sum(p[m] / p["tokens"] for p in per) / len(per)
                               for m in ("joules", "dynamic")} | {
                "tokens": 1.0, "wall": sum(p["wall"] for p in per), "prompts": sum(p["prompts"] for p in per),
                "watt": sum(p["joules"] for p in per) / sum(p["wall"] for p in per),
                "tps": sum(p["tokens"] for p in per) / sum(p["wall"] for p in per)}
    for metric, title in (("joules", "Total energy, J per 100 output tokens"),
                          ("dynamic", "Dynamic energy (above idle), J per 100 output tokens")):
        print(title + "; in brackets: ratio to server-greedy (below 1 = saves energy)")
        print(f"  {'condition':22s}" + "".join(f"{t:>16s}" for t in TASKS + ["all"]))
        for c in conds:
            cells = []
            for t in TASKS + ["all"]:
                a, g = agg.get((c, t)), agg.get(("server-greedy", t))
                if not a:
                    cells.append(f"{'':>16s}")
                    continue
                j = a[metric] / a["tokens"] * 100
                ratio = f" ({j / (g[metric] / g['tokens'] * 100):.2f}x)" if g else ""
                cells.append(f"{j:>9.1f}{ratio:>7s}")
            print(f"  {c:22s}" + "".join(cells))
        print()
    print("Mean power (W) and speed (tok/s), all tasks ('all' above = unweighted mean over tasks)")
    for c in conds:
        a = agg.get((c, "all"))
        if a:
            print(f"  {c:22s} {a['watt']:6.1f} W  {a['tps']:6.1f} tok/s  {int(a['prompts'])} prompts")


if __name__ == "__main__":
    main()
