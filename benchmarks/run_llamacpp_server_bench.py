#!/usr/bin/env python3
"""Benchmark llama-server instances against each other on the benchmark prompts.

Each variant is a running llama-server (name=url). For every prompt the same
greedy completion is requested from each server in turn, so machine load
affects all variants of a prompt alike. The first variant is the reference
for the output-identity check.

    run_llamacpp_server_bench.py --task legal --n-prompts 100 \\
        --servers plain=http://127.0.0.1:8101 ngram3=http://127.0.0.1:8102 \\
        --output results/results_phase0.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def complete(url: str, prompt: str, n_predict: int) -> dict:
    body = json.dumps({
        "prompt": prompt, "n_predict": n_predict, "temperature": 0.0, "seed": 42,
        "cache_prompt": False, "stream": False,
    }).encode("utf-8")
    req = urllib.request.Request(url + "/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=600) as resp:
        out = json.loads(resp.read())
    out["_wall"] = time.perf_counter() - t0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--servers", nargs="+", required=True, help="name=url, reference first")
    ap.add_argument("--task", default="legal", choices=["legal", "medical", "general_text"])
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=100)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    from olifant_speculative.benchmark.datasets import (
        load_general_text_prompts, load_legal_prompts, load_medical_prompts,
    )
    loaders = {"legal": load_legal_prompts, "medical": load_medical_prompts,
               "general_text": load_general_text_prompts}
    prompts = loaders[args.task](n=args.n_prompts)
    servers = [s.split("=", 1) for s in args.servers]
    complete(servers[0][1], prompts[0].text, 8)  # warm-up

    fields = ["variant", "task", "prompt_id", "predicted_n", "predicted_ms", "prompt_n",
              "prompt_ms", "wall_seconds", "decode_tokens_per_second", "draft_n",
              "draft_n_accepted", "identical_to_reference", "timestamp"]
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        for i, p in enumerate(prompts):
            ref_text = None
            for name, url in servers:
                ts = time.time()
                r = complete(url, p.text, args.max_tokens)
                t = r.get("timings", {})
                text = r.get("content", "")
                if ref_text is None:
                    ref_text, same = text, ""
                else:
                    same = int(text == ref_text)
                writer.writerow(dict(
                    variant=name, task=args.task, prompt_id=p.id,
                    predicted_n=t.get("predicted_n", ""), predicted_ms=t.get("predicted_ms", ""),
                    prompt_n=t.get("prompt_n", ""), prompt_ms=t.get("prompt_ms", ""),
                    wall_seconds=r["_wall"],
                    decode_tokens_per_second=t.get("predicted_per_second", ""),
                    draft_n=t.get("draft_n", 0), draft_n_accepted=t.get("draft_n_accepted", 0),
                    identical_to_reference=same, timestamp=ts,
                ))
                fh.flush()
            print(f"{args.task} {i + 1}/{len(prompts)} {p.id}", flush=True)

    rows = list(csv.DictReader(open(out)))
    ref = {r["prompt_id"]: r for r in rows if r["variant"] == servers[0][0]}
    f = lambda r, c: float(r[c] or 0)
    for name, _ in servers:
        v = [r for r in rows if r["variant"] == name]
        tps = sum(f(r, "predicted_n") for r in v) / (sum(f(r, "predicted_ms") for r in v) / 1000)
        ref_tps = sum(f(ref[r["prompt_id"]], "predicted_n") for r in v) / (
            sum(f(ref[r["prompt_id"]], "predicted_ms") for r in v) / 1000)
        wall = sum(f(ref[r["prompt_id"]], "wall_seconds") for r in v) / sum(f(r, "wall_seconds") for r in v)
        dn, da = sum(f(r, "draft_n") for r in v), sum(f(r, "draft_n_accepted") for r in v)
        faster = sum(f(r, "predicted_ms") / max(f(r, "predicted_n"), 1)
                     < f(ref[r["prompt_id"]], "predicted_ms") / max(f(ref[r["prompt_id"]], "predicted_n"), 1)
                     for r in v)
        ident = sum(int(r["identical_to_reference"] or 0) for r in v)
        print(f"{name:10s} decode {tps:5.1f} tok/s = {tps / ref_tps:.2f}x | incl. prompt {wall:.2f}x"
              f" | faster {faster}/{len(v)} | drafted {dn:.0f}, accepted {da / dn if dn else 0:.0%}"
              f" | identical {ident}/{len(v)}")


if __name__ == "__main__":
    main()
