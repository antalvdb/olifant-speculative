#!/usr/bin/env python3
"""Summarise a run_benchmark_cpu.py results CSV: speedup, acceptance, identity per task and k."""
import csv, statistics as st, sys

rows = list(csv.DictReader(open(sys.argv[1])))
for task in ["legal", "medical", "general_text"]:
    R = [r for r in rows if r["task"] == task]
    plain = {r["prompt_id"]: r for r in R if r["k"] == "0"}
    done = {p for p in plain if sum(1 for r in R if r["prompt_id"] == p) == 4}
    if not done:
        continue
    f = lambda r, c: float(r[c])
    print(f"{task}: {len(done)} prompts; plain median "
          f"{st.median(f(plain[p], 'tokens_per_second') for p in done):.1f} tok/s"
          f" (decode-only {st.median(f(plain[p], 'decode_tokens_per_second') for p in done):.1f});"
          f" prompt reading {sum(f(plain[p], 'prefill_seconds') for p in done) / sum(f(plain[p], 'wall_time_seconds') for p in done):.0%} of plain time")
    for k in ["3", "5", "8"]:
        v = [r for r in R if r["k"] == k and r["prompt_id"] in done]
        sp = [f(r, "tokens_per_second") / f(plain[r["prompt_id"]], "tokens_per_second") for r in v]
        agg = (sum(f(r, "n_tokens_generated") for r in v) / sum(f(r, "wall_time_seconds") for r in v)) / (
            sum(f(plain[r["prompt_id"]], "n_tokens_generated") for r in v)
            / sum(f(plain[r["prompt_id"]], "wall_time_seconds") for r in v))
        m = [float(r["first_diff_margin"]) for r in v if r["first_diff_margin"]]
        # decode only: leave out the time to read the prompt, which is the same with and without drafting
        dec = lambda r: f(r, "wall_time_seconds") - f(r, "prefill_seconds")
        agg_dec = (sum(f(r, "n_tokens_generated") for r in v) / sum(dec(r) for r in v)) / (
            sum(f(plain[r["prompt_id"]], "n_tokens_generated") for r in v)
            / sum(dec(plain[r["prompt_id"]]) for r in v))
        print(f"  k={k}: speedup mean {st.mean(sp):.2f}x median {st.median(sp):.2f}x aggregate {agg:.2f}x"
              f" decode-only {agg_dec:.2f}x"
              f" | faster {sum(s > 1 for s in sp)}/{len(sp)}"
              f" | acceptance {st.mean(f(r, 'acceptance_rate') for r in v):.1%}"
              f" | identical {sum(int(r['identical_to_plain']) for r in v)}/{len(v)}"
              + (f" | divergence margin median {st.median(m):.2f} max {max(m):.2f}" if m else ""))
