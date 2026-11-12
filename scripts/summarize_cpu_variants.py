#!/usr/bin/env python3
"""Summarise a `run_benchmark_cpu.py variants` CSV: one line per decoder variant."""
import csv, statistics as st, sys

rows = list(csv.DictReader(open(sys.argv[1])))
f = lambda r, c: float(r[c])
plain = {r["prompt_id"]: r for r in rows if r["variant"] == "plain"}
names = list(dict.fromkeys(r["variant"] for r in rows if r["variant"] != "plain"))
print(f"{len(plain)} prompts; plain median {st.median(f(r, 'tokens_per_second') for r in plain.values()):.1f} tok/s")
for n in names:
    v = [r for r in rows if r["variant"] == n and r["prompt_id"] in plain]
    sp = [f(r, "tokens_per_second") / f(plain[r["prompt_id"]], "tokens_per_second") for r in v]
    agg = (sum(f(r, "n_tokens_generated") for r in v) / sum(f(r, "wall_time_seconds") for r in v)) / (
        sum(f(plain[r["prompt_id"]], "n_tokens_generated") for r in v)
        / sum(f(plain[r["prompt_id"]], "wall_time_seconds") for r in v))
    dec = lambda r: f(r, "wall_time_seconds") - f(r, "prefill_seconds")
    agg_dec = (sum(f(r, "n_tokens_generated") for r in v) / sum(dec(r) for r in v)) / (
        sum(f(plain[r["prompt_id"]], "n_tokens_generated") for r in v)
        / sum(dec(plain[r["prompt_id"]]) for r in v))
    prop, gen = sum(f(r, "n_proposed") for r in v), sum(f(r, "n_tokens_generated") for r in v)
    acc = sum(f(r, "acceptance_rate") * f(r, "n_proposed") for r in v)
    print(f"  {n:14s} speedup {agg:.2f}x (median {st.median(sp):.2f}x) decode-only {agg_dec:.2f}x | faster {sum(s > 1 for s in sp)}/{len(sp)}"
          f" | accepted {acc / prop if prop else 0:.0%} of drafts, {acc / gen:.0%} of output"
          f" | draft time {sum(f(r, 'draft_seconds') for r in v) / sum(f(r, 'wall_time_seconds') for r in v):.1%}"
          f" | identical {sum(int(r['identical_to_plain']) for r in v)}/{len(v)}")
