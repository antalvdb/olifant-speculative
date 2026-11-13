#!/usr/bin/env python3
"""Throughput of one llama-server under concurrent requests.

Sends --requests greedy completions with --concurrency of them in flight and
reports generated tokens per second for the whole server. Prompts come from
the JSON kit, so no dataset download is needed.

    run_llamacpp_concurrency.py --url http://127.0.0.1:8101 --concurrency 8 \\
        --requests 64 --prompts snellius/benchmark_prompts.json --task legal
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor


def complete(url: str, prompt: str, n_predict: int) -> dict:
    body = json.dumps({"prompt": prompt, "n_predict": n_predict, "temperature": 0.0,
                       "cache_prompt": False, "stream": False}).encode("utf-8")
    req = urllib.request.Request(url + "/completion", data=body,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as resp:
        return json.loads(resp.read()).get("timings", {})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--concurrency", type=int, required=True)
    ap.add_argument("--requests", type=int, default=64)
    ap.add_argument("--max-tokens", type=int, default=100)
    ap.add_argument("--prompts", default="snellius/benchmark_prompts.json")
    ap.add_argument("--task", default="legal")
    ap.add_argument("--label", default="")
    args = ap.parse_args()

    prompts = [r["prompt"] for r in json.load(open(args.prompts)) if r["task"] == args.task]
    jobs = [prompts[i % len(prompts)] for i in range(args.requests)]
    complete(args.url, prompts[0], 8)  # warm-up
    t0 = time.perf_counter()
    with ThreadPoolExecutor(args.concurrency) as pool:
        timings = list(pool.map(lambda p: complete(args.url, p, args.max_tokens), jobs))
    wall = time.perf_counter() - t0
    out_tok = sum(t.get("predicted_n", 0) for t in timings)
    in_tok = sum(t.get("prompt_n", 0) for t in timings)
    print(json.dumps({
        "label": args.label, "concurrency": args.concurrency, "requests": args.requests,
        "wall_seconds": round(wall, 2), "output_tokens": out_tok, "prompt_tokens": in_tok,
        "output_tokens_per_second": round(out_tok / wall, 2),
        "all_tokens_per_second": round((out_tok + in_tok) / wall, 2),
        "requests_per_hour": round(args.requests / wall * 3600),
        "drafted": sum(t.get("draft_n", 0) for t in timings),
        "draft_accepted": sum(t.get("draft_n_accepted", 0) for t in timings),
    }), flush=True)


if __name__ == "__main__":
    main()
