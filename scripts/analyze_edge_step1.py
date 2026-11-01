"""Summarise the edge-drafter step 1 sweep (results/edge_study/step1_<label>.jsonl).

Per condition and task: throughput (total tokens / total wall time), speed
relative to server-greedy, tokens per forward pass (tau), bytes per output
token each way, and whether every output equals plain greedy decoding.

    python scripts/analyze_edge_step1.py mlx hf-qwen7b,hf-qwen7b-rerun

A comma-joined label merges runs: a condition present in a later run replaces
that condition from the earlier ones (used to swap in reruns of conditions
spoiled by background GPU load).
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TASKS = ["general_text", "legal", "rewrite", "correct_en", "correct_en_plain", "correct_nl"]


def main():
    for label in sys.argv[1:] or ["mlx"]:
        rows = []
        for part in label.split(","):
            new = [json.loads(l) for l in (ROOT / "results" / "edge_study" / f"step1_{part}.jsonl").open()]
            replaced = {r["condition"] for r in new}
            rows = [r for r in rows if r["condition"] not in replaced] + new
        greedy = {(r["task"], r["prompt_id"]): r["tokens"] for r in rows if r["condition"] == "server-greedy"}
        agg = defaultdict(lambda: defaultdict(float))
        order = {c: i for i, c in enumerate(dict.fromkeys(r["condition"] for r in sorted(rows, key=lambda r: r["t_start"])))}
        conds = sorted({r["condition"] for r in rows}, key=lambda c: (c != "server-greedy", c.startswith("edge"), order[c]))
        for r in rows:
            for key in ((r["condition"], r["task"]), (r["condition"], "all")):
                a = agg[key]
                a["tok"] += r["n_tokens"]
                a["wall"] += r["wall"]
                a["rounds"] += r["rounds"]
                a["up"] += r["bytes_up"]
                a["down"] += r["bytes_down"]
                a["n"] += 1
                a["same"] += r["tokens"] == greedy.get((r["task"], r["prompt_id"]))
        tasks = [t for t in TASKS if (conds[0], t) in agg] + ["all"]
        print(f"\n== {label} ==  speed vs server-greedy (tok/s), tau = tokens per forward pass")
        print(f"{'condition':22s}" + "".join(f"{t:>20s}" for t in tasks) + "   B up/tok  B down/tok  lossless")
        for c in conds:
            cells = []
            for t in tasks:
                a, g = agg[(c, t)], agg[("server-greedy", t)]
                speed = (a["tok"] / a["wall"]) / (g["tok"] / g["wall"])
                cells.append(f"{speed:6.2f}x {a['tok'] / a['wall']:5.1f} t{a['tok'] / a['rounds']:4.1f}")
            a = agg[(c, "all")]
            print(f"{c:22s}" + "".join(f"{x:>20s}" for x in cells)
                  + f"   {a['up'] / a['tok']:8.1f}  {a['down'] / a['tok']:10.1f}  {int(a['same'])}/{int(a['n'])}")


if __name__ == "__main__":
    main()
