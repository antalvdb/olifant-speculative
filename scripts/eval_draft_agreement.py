#!/usr/bin/env python3
"""Offline draft quality of an Olifant model against fixed verifier continuations.

No big model is run. For each benchmark prompt, the stored greedy continuation
of the verifier (Mistral-7B) is replayed: Olifant drafts k tokens, the longest
prefix that matches the continuation is accepted, plus one verifier token, as
in speculative decoding. Reports acceptance and tokens per step per task, with
an optional probability gate (needs an instance base with distributions).

    eval_draft_agreement.py --model-dir models/olifant-eurlex \\
        --prompts snellius/benchmark_prompts.json --k 3 5 8 --min-prob 0 0.8
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "benchmarks"))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--prompts", default="snellius/benchmark_prompts.json")
    ap.add_argument("--tokenizer", default="mistralai/Mistral-7B-v0.1")
    ap.add_argument("--k", nargs="+", type=int, default=[3, 5, 8])
    ap.add_argument("--min-prob", nargs="+", type=float, default=[0.0])
    ap.add_argument("--min-count", nargs="+", type=int, default=[0],
                    help="minimum training examples behind the predicted token (needs +D)")
    ap.add_argument("--tasks", nargs="+", default=["legal", "medical", "general_text"])
    args = ap.parse_args()

    from transformers import AutoTokenizer
    from run_benchmark_cpu import GatedOlifant

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    with_prob = any(p > 0 for p in args.min_prob) or any(c > 0 for c in args.min_count)
    t0 = time.time()
    draft = GatedOlifant(args.model_dir, tok, with_prob=with_prob)
    draft.draft_ids(tok.encode("The first query loads the model"), 1)
    print(f"model {args.model_dir}: loaded in {time.time() - t0:.0f} s")
    rows = json.load(open(args.prompts))

    for task in args.tasks:
        items = []
        for r in (r for r in rows if r["task"] == task):
            if "reference_ids" in r:   # kit made by make_reference_continuations.py
                prompt_ids, ref_ids = r["prompt_ids"], r["reference_ids"]
            else:
                prompt_ids = tok.encode(r["prompt"], add_special_tokens=True)
                ref_ids = tok.encode(r["prompt"] + r["reference"], add_special_tokens=True)[len(prompt_ids):]
            items.append((prompt_ids, ref_ids))
        for p_min, c_min in [(p, c) for p in args.min_prob for c in args.min_count]:
            draft.min_prob, draft.min_count = p_min, c_min
            for k in args.k:
                steps = proposed = accepted = tokens = first_ok = 0
                t1 = time.time()
                for prompt_ids, ref in items:
                    ctx, i = list(prompt_ids), 0
                    while i < len(ref):
                        d = draft.draft_ids(ctx, min(k, len(ref) - i))
                        a = 0
                        while a < len(d) and d[a] == ref[i + a]:
                            a += 1
                        take = min(a + 1, len(ref) - i)   # accepted draft + one verifier token
                        ctx.extend(ref[i:i + take])
                        i += take
                        steps += 1
                        proposed += len(d)
                        accepted += a
                        tokens += take
                        first_ok += bool(d) and a > 0
                print(f"  {task:12s} k={k} p>={p_min:.1f} count>={c_min}: accepted {accepted / proposed if proposed else 0:6.1%} of drafts,"
                      f" {accepted / tokens:5.1%} of output | {tokens / steps:.2f} tokens/step"
                      f" | first token right in {first_ok / steps:5.1%} of steps"
                      f" | {1000 * (time.time() - t1) / max(proposed, 1):.2f} ms per drafted token")
    draft.close()


if __name__ == "__main__":
    main()
