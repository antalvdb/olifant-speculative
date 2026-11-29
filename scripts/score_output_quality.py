"""Quality check of benchmark outputs that differ from plain greedy decoding.

Reads the .texts.jsonl files written by `run_benchmark_cpu.py variants` and
compares every output that differs from the plain output of the same prompt on
three measures:

  logprob   mean log-probability per token of the continuation under the
            verifier itself (one pass over prompt + continuation)
  overlap   ROUGE-L F1 (longest common subsequence over words) against the
            true continuation of the source document
  repeat    share of word 4-grams that already occurred earlier in the output

Usage:
    python scripts/score_output_quality.py --gguf model.gguf \
        --prompts-file snellius/benchmark_prompts.json \
        --texts a.texts.jsonl b.texts.jsonl --output scores.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict

import numpy as np


def lcs(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(hyp: str, ref: str) -> float:
    h, r = hyp.split(), ref.split()
    r = r[: len(h)]                      # the reference is longer than the output
    n = lcs(h, r)
    if not n:
        return 0.0
    p, q = n / len(h), n / len(r)
    return 2 * p * q / (p + q)


def repeat_share(text: str, n: int = 4) -> float:
    w = text.split()
    grams = [tuple(w[i:i + n]) for i in range(len(w) - n + 1)]
    if not grams:
        return 0.0
    seen, rep = set(), 0
    for g in grams:
        rep += g in seen
        seen.add(g)
    return rep / len(grams)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--prompts-file", required=True)
    ap.add_argument("--texts", nargs="+", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    from llama_cpp import Llama

    prompts = {p["id"]: p for p in json.load(open(args.prompts_file))}
    rows = [json.loads(line) for f in args.texts for line in open(f)]
    plain = {r["prompt_id"]: r["text"] for r in rows if r["variant"] == "plain"}

    llm = Llama(args.gguf, n_ctx=1024, n_threads=args.threads, n_threads_batch=args.threads,
                n_gpu_layers=0, logits_all=True, verbose=False)

    def logprob(pid: str, text: str) -> float:
        p_ids = llm.tokenize(prompts[pid]["prompt"].encode(), add_bos=True)
        ids = llm.tokenize((prompts[pid]["prompt"] + " " + text).encode(), add_bos=True)
        llm.reset()
        llm.eval(ids)
        lp = []
        for i in range(len(p_ids) - 1, len(ids) - 1):
            row = np.asarray(llm.scores[i], dtype=np.float64)
            row -= row.max()
            lp.append(float(row[ids[i + 1]] - np.log(np.exp(row).sum())))
        return float(np.mean(lp))

    cache: dict[tuple[str, str], dict] = {}

    def score(pid: str, text: str) -> dict:
        key = (pid, text)
        if key not in cache:
            cache[key] = dict(logprob=logprob(pid, text),
                              overlap=rouge_l(text, prompts[pid]["reference"]),
                              repeat=repeat_share(text))
            print(f"scored {len(cache)}", flush=True)
        return cache[key]

    pairs = defaultdict(list)            # variant -> [(plain scores, variant scores, pid)]
    for r in rows:
        if r["variant"] == "plain" or r["text"] == plain[r["prompt_id"]]:
            continue
        pairs[r["variant"]].append((score(r["prompt_id"], plain[r["prompt_id"]]),
                                    score(r["prompt_id"], r["text"]), r["prompt_id"]))

    summary = {}
    print(f"\n{'variant':18s} {'n':>4s} | logprob plain / variant (variant better in) |"
          " overlap plain / variant | repeat plain / variant")
    for v, ps in pairs.items():
        s = {"n": len(ps)}
        for m in ("logprob", "overlap", "repeat"):
            a = [p[0][m] for p in ps]
            b = [p[1][m] for p in ps]
            s[m] = dict(plain=st.mean(a), variant=st.mean(b),
                        variant_higher=sum(y > x for x, y in zip(a, b)),
                        median_diff=st.median(y - x for x, y in zip(a, b)))
        summary[v] = s
        print(f"{v:18s} {s['n']:4d} | {s['logprob']['plain']:6.3f} / {s['logprob']['variant']:6.3f}"
              f" ({s['logprob']['variant_higher']:3d}) | {s['overlap']['plain']:.3f} /"
              f" {s['overlap']['variant']:.3f} | {s['repeat']['plain']:.3f} / {s['repeat']['variant']:.3f}")
    json.dump(dict(summary=summary,
                   pairs={v: [dict(prompt_id=p[2], plain=p[0], variant=p[1]) for p in ps]
                          for v, ps in pairs.items()}),
              open(args.output, "w"), indent=1)


if __name__ == "__main__":
    main()
