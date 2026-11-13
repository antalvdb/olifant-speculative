#!/usr/bin/env python3
"""Greedy continuations of a Transformers model for the benchmark prompts.

Writes a prompt kit like snellius/benchmark_prompts.json, with the model's own
greedy continuation as token IDs, for scripts/eval_draft_agreement.py. Use it
to get references in another tokenizer, e.g. GPT-2:

    make_reference_continuations.py --model gpt2-xl \\
        --prompts snellius/benchmark_prompts.json --output snellius/benchmark_prompts_gpt2xl.json
"""
import argparse
import json

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="gpt2-xl")
ap.add_argument("--prompts", default="snellius/benchmark_prompts.json")
ap.add_argument("--output", required=True)
ap.add_argument("--max-new-tokens", type=int, default=100)
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForCausalLM.from_pretrained(args.model).eval()
rows = json.load(open(args.prompts))
out = []
for i, r in enumerate(rows):
    ids = tok(r["prompt"], return_tensors="pt")
    n = ids["input_ids"].shape[1]
    with torch.no_grad():
        gen = model.generate(**ids, max_new_tokens=args.max_new_tokens, do_sample=False,
                             pad_token_id=tok.eos_token_id)
    new = gen[0, n:].tolist()
    out.append({"task": r["task"], "id": r["id"], "prompt": r["prompt"], "model": args.model,
                "prompt_ids": ids["input_ids"][0].tolist(), "reference_ids": new,
                "reference": tok.decode(new)})
    if (i + 1) % 25 == 0:
        print(f"{i + 1}/{len(rows)}", flush=True)
json.dump(out, open(args.output, "w"), ensure_ascii=False, indent=1)
