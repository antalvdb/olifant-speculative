"""Benchmark the native `igtree` drafter in a llama.cpp fork against plain decoding.

Starts `llama-server` once per configuration, sends every prompt as a greedy
completion and records the server's own timings.

A configuration is `plain` or `igtree[:nN][:pX][:cN]`, for example
`igtree:n5:p0.8:c3` (at most 5 draft tokens, probability at least 0.8, at
least 3 training examples). Parts left out take the server's defaults.

Any other drafter can be compared with `--variant NAME SERVER ARGS`: the
configuration NAME then starts SERVER with the extra arguments ARGS. Leading
`KEY=VALUE` words in ARGS are set in the server's environment.

Usage:
    python benchmarks/run_llamaserver_igtree.py \
        --server ../llama.cpp/build/bin/llama-server --model mistral-7b-v0.1.Q4_K_M.gguf \
        --igtree models/gguf/olifant-eurlex.gguf --prompts-file snellius/benchmark_prompts.json \
        --tasks legal --configs plain igtree:n5:p0.8:c3 --gpu-layers 0 --threads 6 \
        --output results/results_llamaserver_igtree.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import socket
import statistics as st
import subprocess
import time
import urllib.request
from pathlib import Path


def post(url: str, payload: dict, timeout: float = 600.0) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def start_server(args, config: str, log) -> tuple[subprocess.Popen, str]:
    with socket.socket() as sk:
        sk.bind(("127.0.0.1", 0))
        port = sk.getsockname()[1]
    variants = {v[0]: v for v in args.variant}
    server, extra, env = args.server, [], None
    if config in variants:
        server = variants[config][1]
        extra = shlex.split(variants[config][2])
        env = dict(os.environ)
        while extra and "=" in extra[0] and not extra[0].startswith("-"):
            key, value = extra.pop(0).split("=", 1)
            env[key] = value
    cmd = [server, "-m", args.model, "--host", "127.0.0.1", "--port", str(port), "-np", "1",
           "-c", str(args.ctx), "-ngl", str(args.gpu_layers), "--no-cache-prompt"]
    if args.threads:
        cmd += ["-t", str(args.threads), "-tb", str(args.threads)]
    parts = config.split(":")
    if parts[0] == "igtree":
        cmd += ["--spec-igtree-model", args.igtree]
        for part in parts[1:]:
            flag = {"n": "--spec-igtree-n-max", "p": "--spec-igtree-p-min", "c": "--spec-igtree-min-count"}[part[0]]
            cmd += [flag, part[1:]]
    elif config in variants:
        cmd += extra
    elif parts[0] != "plain":
        raise ValueError(f"unknown configuration {config!r}")
    log.write(f"\n=== {config}: {' '.join(cmd)}\n")
    log.flush()
    proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
    base = f"http://127.0.0.1:{port}"
    for _ in range(600):
        if proc.poll() is not None:
            raise RuntimeError(f"llama-server exited ({proc.returncode}) for {config}; see the log")
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as r:
                if r.status == 200:
                    return proc, base
        except OSError:
            pass
        time.sleep(0.5)
    proc.kill()
    raise RuntimeError("llama-server did not become ready")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True, help="GGUF of the big model")
    ap.add_argument("--igtree", required=True, help="GGUF of the Olifant IGTree")
    ap.add_argument("--prompts-file", default="snellius/benchmark_prompts.json")
    ap.add_argument("--tasks", nargs="+", default=["legal"])
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=100)
    ap.add_argument("--configs", nargs="+", default=["plain", "igtree"])
    ap.add_argument("--variant", nargs=3, action="append", default=[], metavar=("NAME", "SERVER", "ARGS"),
                    help="another drafter to compare: configuration NAME runs SERVER with ARGS")
    ap.add_argument("--gpu-layers", type=int, default=0)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--output", default="results/results_llamaserver_igtree.csv")
    args = ap.parse_args()

    prompts = [p for p in json.loads(Path(args.prompts_file).read_text()) if p["task"] in args.tasks]
    by_task: dict[str, list[dict]] = {}
    for p in prompts:
        by_task.setdefault(p["task"], []).append(p)
    prompts = [p for t in args.tasks for p in by_task.get(t, [])[:args.n_prompts]]

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    texts = out.with_suffix(".texts.jsonl")
    fields = ["config", "task", "prompt_id", "tokens", "tokens_per_second", "decode_ms",
              "draft_tokens", "draft_tokens_accepted", "identical_to_plain"]
    rows: list[dict] = []
    plain: dict[str, str] = {}
    with out.with_suffix(".server.log").open("w") as log, texts.open("w") as tf:
        for config in args.configs:
            proc, base = start_server(args, config, log)
            try:
                post(base + "/completion", {"prompt": "Hello", "n_predict": 4, "temperature": 0})   # warm-up
                for p in prompts:
                    r = post(base + "/completion", {
                        "prompt": p["prompt"], "n_predict": args.max_tokens, "temperature": 0,
                        "seed": 42, "cache_prompt": False})
                    t = r["timings"]
                    if config == "plain":
                        plain[p["id"]] = r["content"]
                    rows.append(dict(
                        config=config, task=p["task"], prompt_id=p["id"], tokens=t["predicted_n"],
                        tokens_per_second=round(t["predicted_per_second"], 3), decode_ms=round(t["predicted_ms"], 1),
                        draft_tokens=t.get("draft_n", 0), draft_tokens_accepted=t.get("draft_n_accepted", 0),
                        identical_to_plain=int(r["content"] == plain[p["id"]]) if p["id"] in plain else ""))
                    tf.write(json.dumps(dict(config=config, prompt_id=p["id"], text=r["content"])) + "\n")
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    proc.kill()
            print(f"{config}: {len(prompts)} prompts done", flush=True)

    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    for task in args.tasks:
        base_rows = {r["prompt_id"]: r for r in rows if r["config"] == "plain" and r["task"] == task}
        if not base_rows:
            continue
        ms = lambda rs: sum(r["decode_ms"] for r in rs) / max(sum(r["tokens"] for r in rs), 1)
        print(f"\n{task}: {len(base_rows)} prompts; plain median "
              f"{st.median(r['tokens_per_second'] for r in base_rows.values()):.1f} tok/s")
        for config in args.configs:
            rs = [r for r in rows if r["config"] == config and r["task"] == task]
            if config == "plain" or not rs:
                continue
            ratios = [r["tokens_per_second"] / base_rows[r["prompt_id"]]["tokens_per_second"] for r in rs]
            drafted = sum(r["draft_tokens"] for r in rs)
            accepted = sum(r["draft_tokens_accepted"] for r in rs)
            print(f"  {config:<22} speedup {ms(list(base_rows.values())) / ms(rs):.2f}x (median {st.median(ratios):.2f}x)"
                  f" | faster {sum(x > 1 for x in ratios)}/{len(rs)}"
                  f" | accepted {100 * accepted / max(drafted, 1):.0f}% of drafts,"
                  f" {100 * accepted / max(sum(r['tokens'] for r in rs), 1):.0f}% of output"
                  f" | identical {sum(r['identical_to_plain'] == 1 for r in rs)}/{len(rs)}")


if __name__ == "__main__":
    main()
