"""Stage 2, step 2: offline replay of edge drafting against cloud references.

Reads the greedy Hetzner references (api_references_stage2.py) and replays
edge drafters over them in the verifier's own token strings. Under greedy
verification everything below follows from the reference and the drafter
alone; the cloud is only needed again to validate (Stage 3).

Two protocols:

  lossless  speculative rounds: the edge proposes up to k tokens, the cloud
            verifies by prompt logprobs and returns the accepted prefix plus
            one token. Costs come from the Stage 1 measurements (round
            latency by context length, ~145 bytes down per prompt token,
            20 requests per minute).
  edge      lossy edge-first: at each position the edge emits its own token if
            its confidence clears a threshold; otherwise it asks the cloud for
            a chunk of m tokens (plain generation, no logprobs). Teacher-forced:
            the edge's accuracy is measured with the true context at every
            position, so "first error" is where a live run would first diverge
            from the cloud's output.

Drafters (all on the cloud tokenizer's strings, prompt + output):
  pld-recent   prompt lookup, most recent match, backoff 3..1
  pld-floor3   prompt lookup, most recent match, orders 3 only (abstains below)
  sm           session memory (recency-weighted 4-gram store, entropy confidence)
  sm-gated     session memory with the beta=0.5 gate
  olifant      IGTree instance base (matched domain), next token only, via the
               Mistral tokenizer and character-level agreement; edge protocol only
               (--olifant; slow, cached to results/api_probe/stage2_olifant_preds.jsonl)

Confidence used by the edge protocol: pld = longest matching n-gram (up to 8);
sm = SessionNgramMemory confidence; olifant = share of the majority class.

    python scripts/replay_stage2.py [--olifant]

Outputs results/api_probe/stage2_replay_{lossless,edge}.csv and prints summaries.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from olifant_speculative.draft_models.prompt_lookup_ref import (  # noqa: E402
    GatedPromptLookupDraftModel,
    PromptLookupRefDraftModel,
)
from olifant_speculative.draft_models.session_ngram import SessionNgramMemory  # noqa: E402

P = ROOT / "results" / "api_probe"
REFS = P / "stage2_refs_hetzner.jsonl"
OLIFANT_CACHE = P / "stage2_olifant_preds.jsonl"

# Stage 1 (Hetzner, 2026-10-20): medians, interpolated linearly in context length.
ROUND_CTX, ROUND_L = [140, 600, 2400, 4500], [0.27, 0.33, 0.50, 0.63]
TTFT_CTX, TTFT_S = [100, 2000], [0.24, 0.32]
RATE_CTX, RATE_TPS = [100, 2000], [57.5, 72.5]
BYTES_UP_PER_PROMPT_TOKEN = 3.6      # chat JSON request
BYTES_DOWN_PER_PROMPT_TOKEN = 145.0  # prompt_logprobs=1 response
BYTES_DOWN_PER_STREAMED_TOKEN = 300.0
BYTES_DOWN_CHUNK = 700.0             # non-streaming response overhead
BYTES_PER_CHAR = 1.0
REQUEST_INTERVAL = 3.0               # 20 requests per minute

KS = [4, 8, 16, 32, 64]
CHUNKS = [8, 32]
OLIFANT_IBASE = {"general_text": "olifant-wikitext", "rewrite": "olifant-wikitext",
                 "legal": "olifant-eurlex", "correct_en": "olifant-wikitext",
                 "correct_nl": "olifant-dutch-wiki"}


def interp(x, xs, ys):
    return float(np.interp(x, xs, ys))


def load_refs():
    rows = [json.loads(l) for l in REFS.open(encoding="utf-8")]
    for r in rows:
        g = r["gen_tokens"]
        if g and g[-1] == "<|im_end|>":
            g = g[:-1]
        r["gen"] = g
        # The chat template's assistant header follows the user turn; drafters
        # see the prompt as the server tokenized it.
        r["ctx"] = r["prompt_tokens"]
    return rows


# ── lossless rounds ──────────────────────────────────────────────────────────

def lossless(row, drafter, k):
    ctx, gen = list(row["ctx"]), row["gen"]
    n0, i, rounds, proposed, accepted = len(ctx), 0, 0, 0, 0
    t = bytes_up = bytes_down = prefill = 0.0
    while i < len(gen):
        seq = ctx + gen[:i]
        d = drafter.draft_ids(seq, k) if drafter else []
        a = 0
        while a < len(d) and i + a < len(gen) and d[a] == gen[i + a]:
            a += 1
        n_prompt = len(seq) + len(d)  # context plus draft is scored
        t += interp(n_prompt, ROUND_CTX, ROUND_L)
        bytes_up += n_prompt * BYTES_UP_PER_PROMPT_TOKEN
        bytes_down += n_prompt * BYTES_DOWN_PER_PROMPT_TOKEN
        prefill += n_prompt
        rounds += 1
        proposed += len(d)
        accepted += a
        i += a + 1
    N = len(gen)
    return {"rounds": rounds, "tau": N / rounds, "proposed": proposed, "accepted": accepted,
            "time": t, "time_ratelimited": max(t, rounds * REQUEST_INTERVAL),
            "bytes_up": bytes_up, "bytes_down": bytes_down, "cloud_tokens": prefill + rounds,
            "N": N, "n_prompt": n0}


def plain(row):
    n0, N = len(row["ctx"]), len(row["gen"])
    return {"time": interp(n0, TTFT_CTX, TTFT_S) + N / interp(n0, RATE_CTX, RATE_TPS),
            "bytes_up": n0 * BYTES_UP_PER_PROMPT_TOKEN,
            "bytes_down": N * BYTES_DOWN_PER_STREAMED_TOKEN,
            "cloud_tokens": n0 + N, "N": N}


# ── per-position edge predictions (teacher-forced) ──────────────────────────

class IncSessionMemory:
    """SessionNgramMemory, built incrementally.

    SessionNgramMemory.ingest weights the observation at position i by
    decay**(n-1-i); every distribution is normalised, so weighting by
    decay**(-i) instead gives identical predictions and confidences while
    allowing one pass over the sequence.
    """

    def __init__(self, order=4, decay=0.95):
        self.order, self.decay = order, decay
        self.counts = defaultdict(lambda: defaultdict(float))
        self.seq = []

    def append(self, tok):
        self.seq.append(tok)
        i = len(self.seq) - 1
        if i == 0:
            return
        w = self.decay ** (-i)
        for o in range(1, min(self.order, i) + 1):
            self.counts[tuple(self.seq[i - o:i])][tok] += w

    def predict(self):
        ctx = self.seq
        for o in range(min(self.order, len(ctx)), 0, -1):
            raw = self.counts.get(tuple(ctx[-o:]))
            if raw:
                total = sum(raw.values())
                dist = {t: w / total for t, w in raw.items()}
                return max(dist, key=dist.__getitem__), SessionNgramMemory._confidence(
                    SessionNgramMemory, dist, o)
        return None, 0.0


class IncLookup:
    """Most recent n-gram match up to order 8; confidence = matched order."""

    MAX = 8

    def __init__(self):
        self.seq = []
        self.last = [dict() for _ in range(self.MAX + 1)]  # n-gram -> index of next token

    def append(self, tok):
        self.seq.append(tok)
        j = len(self.seq) - 1  # tok is the continuation of n-grams ending at j-1
        for n in range(1, self.MAX + 1):
            if j - n < 0:
                break
            self.last[n][tuple(self.seq[j - n:j])] = j

    def predict(self):
        L = len(self.seq)
        for n in range(min(self.MAX, L), 0, -1):
            nxt = self.last[n].get(tuple(self.seq[L - n:]))
            if nxt is not None:
                return self.seq[nxt], n
        return None, 0


def edge_predictions(row):
    """Per generated position: (prediction, confidence) for pld and sm."""
    sm, pl = IncSessionMemory(), IncLookup()
    for t in row["ctx"]:
        sm.append(t)
        pl.append(t)
    out = {"pld": [], "sm": []}
    for tok in row["gen"]:
        out["pld"].append(pl.predict())
        out["sm"].append(sm.predict())
        sm.append(tok)
        pl.append(tok)
    return out


def olifant_predictions(rows):
    """Per generated position: (prediction text, majority share), cached."""
    cache = {}
    if OLIFANT_CACHE.exists():
        for l in OLIFANT_CACHE.open(encoding="utf-8"):
            c = json.loads(l)
            cache[(c["task"], c["prompt_id"])] = c["preds"]
    todo = [r for r in rows if (r["task"], r["prompt_id"]) not in cache]
    if todo:
        from olifant_speculative.draft_models.olifant import OlifantDraftModel
        by_ibase = defaultdict(list)
        for r in todo:
            by_ibase[OLIFANT_IBASE[r["task"]]].append(r)
        for ibase, rs in by_ibase.items():
            cfg = json.loads((ROOT / "models" / ibase / "olifant_config.json").read_text())
            # Ibases built without stored distributions give a label only;
            # their confidence is recorded as 0, so only theta=0 is meaningful.
            has_dist = cfg.get("distribution", True)
            model = OlifantDraftModel(str(ROOT / "models" / ibase), with_distributions=has_dist)
            tok = model.tokenizer
            for r in rs:
                user = r["user"]
                text, preds = "", []
                for g in r["gen"]:
                    tail = (user + "\n" + text)[-120:]
                    pieces = tok.tokenize(tail)
                    if has_dist:
                        label, dist = model.predict_dist(pieces)
                    else:
                        label, dist = model.predict_next(pieces), {}
                    conf = max(dist.values()) if dist else 0.0
                    preds.append([label.replace("▁", " ") if label else None, conf])
                    text += g
                cache[(r["task"], r["prompt_id"])] = preds
                with OLIFANT_CACHE.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"task": r["task"], "prompt_id": r["prompt_id"],
                                        "preds": preds}, ensure_ascii=False) + "\n")
                print(f"  olifant {ibase} {r['task']} {r['prompt_id']}", flush=True)
            model.close()
    return cache


def agree_flags(row, preds, char_level):
    """1 where the edge's prediction matches the cloud's next token (or text)."""
    gen = row["gen"]
    if not char_level:
        return [p is not None and p == g for (p, _), g in zip(preds, gen)]
    text = "".join(gen)
    flags, pos = [], 0
    for (p, _), g in zip(preds, gen):
        flags.append(bool(p) and text.startswith(p, pos))
        pos += len(g)
    return flags


def edge_walk(row, preds, flags, theta, m):
    """Lossy edge-first: emit own token when confident, else ask the cloud for m."""
    gen, n0 = row["gen"], len(row["ctx"])
    N = len(gen)
    i = edge = wrong = calls = cloud_gen = 0
    first_error = None
    t = bytes_up = bytes_down = prefill = 0.0
    while i < N:
        p, c = preds[i]
        if p is not None and c >= theta:
            edge += 1
            if not flags[i]:
                wrong += 1
                if first_error is None:
                    first_error = i
            i += 1
            continue
        ctx = n0 + i
        got = min(m, N - i)
        calls += 1
        cloud_gen += got
        prefill += ctx
        t += interp(ctx, TTFT_CTX, TTFT_S) + got / interp(ctx, RATE_CTX, RATE_TPS)
        bytes_up += ctx * BYTES_UP_PER_PROMPT_TOKEN
        bytes_down += BYTES_DOWN_CHUNK + got * 4 * BYTES_PER_CHAR
        i += got
    return {"edge_share": edge / N, "edge_acc": (edge - wrong) / edge if edge else float("nan"),
            "first_error": N if first_error is None else first_error, "calls": calls,
            "cloud_gen": cloud_gen, "cloud_tokens": prefill + cloud_gen, "time": t,
            "time_ratelimited": max(t, calls * REQUEST_INTERVAL),
            "bytes_up": bytes_up, "bytes_down": bytes_down, "N": N}


# ── driver ───────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--olifant", action="store_true")
    args = ap.parse_args()
    rows = load_refs()
    tasks = sorted({r["task"] for r in rows})
    print(f"{len(rows)} references; tokens per task: "
          + ", ".join(f"{t} {np.mean([len(r['gen']) for r in rows if r['task'] == t]):.0f}" for t in tasks))

    drafters = {"pld-recent": PromptLookupRefDraftModel(3, "recent"),
                "pld-floor3": GatedPromptLookupDraftModel(3, min_ngram=3)}

    # Lossless rounds.
    out = []
    for r in rows:
        base = plain(r)
        out.append({"task": r["task"], "prompt_id": r["prompt_id"], "drafter": "plain-stream",
                    "k": 0, **base})
        for name, d in drafters.items():
            for k in KS:
                out.append({"task": r["task"], "prompt_id": r["prompt_id"], "drafter": name,
                            "k": k, **lossless(r, d, k)})
    write_csv(P / "stage2_replay_lossless.csv", out)
    print_lossless(out, tasks)

    # Edge-first (lossy).
    edge_rows = []
    oli = olifant_predictions(rows) if args.olifant else {}
    for r in rows:
        preds = edge_predictions(r)
        variants = {"pld": (preds["pld"], [1, 2, 3, 4, 6, 8]),
                    "sm": (preds["sm"], [0.0, 0.25, 0.5, 0.75, 0.9])}
        flags = {"pld": agree_flags(r, preds["pld"], False), "sm": agree_flags(r, preds["sm"], False)}
        key = (r["task"], r["prompt_id"])
        if key in oli:
            variants["olifant"] = ([tuple(x) for x in oli[key]], [0.0, 0.5, 0.75, 0.9, 0.99])
            flags["olifant"] = agree_flags(r, variants["olifant"][0], True)
        for name, (p, thetas) in variants.items():
            for theta in thetas:
                for m in CHUNKS:
                    edge_rows.append({"task": r["task"], "prompt_id": r["prompt_id"],
                                      "drafter": name, "theta": theta, "m": m,
                                      **edge_walk(r, p, flags[name], theta, m)})
    write_csv(P / "stage2_replay_edge.csv", edge_rows)
    print_edge(edge_rows, out, tasks)


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        fields = list(dict.fromkeys(k for r in rows for k in r))
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def agg(rows, key):
    return float(np.mean([r[key] for r in rows]))


def print_lossless(out, tasks):
    print("\nLOSSLESS rounds (per prompt means). Ratios are against plain streaming.")
    print(f"{'task':13} {'drafter':11} {'k':>3} {'tau':>5} {'rounds':>6} {'time':>6} {'x plain':>7}"
          f" {'x (20/min)':>10} {'MB down':>8} {'x plain':>8} {'cloud tok':>9}")
    for t in tasks:
        base = [r for r in out if r["task"] == t and r["drafter"] == "plain-stream"]
        bt, bb, bc = agg(base, "time"), agg(base, "bytes_down"), agg(base, "cloud_tokens")
        print(f"{t:13} {'plain':11} {'-':>3} {'':>5} {1:>6} {bt:6.1f} {1:7.2f} {1:10.2f}"
              f" {bb / 1e6:8.3f} {1:8.1f} {bc:9.0f}")
        for d in ("pld-recent", "pld-floor3"):
            for k in KS:
                rs = [r for r in out if r["task"] == t and r["drafter"] == d and r["k"] == k]
                print(f"{t:13} {d:11} {k:>3} {agg(rs, 'tau'):5.2f} {agg(rs, 'rounds'):6.0f}"
                      f" {agg(rs, 'time'):6.1f} {bt / agg(rs, 'time'):7.2f}"
                      f" {bt / agg(rs, 'time_ratelimited'):10.3f} {agg(rs, 'bytes_down') / 1e6:8.2f}"
                      f" {agg(rs, 'bytes_down') / bb:8.0f} {agg(rs, 'cloud_tokens'):9.0f}")


def print_edge(rows, out, tasks):
    print("\nEDGE-FIRST (lossy, teacher-forced; per prompt means). m = cloud chunk size.")
    print(f"{'task':13} {'drafter':8} {'theta':>5} {'m':>3} {'edge%':>6} {'acc%':>6} {'1st err':>7}"
          f" {'calls':>6} {'cloud gen%':>10} {'cloud tok x':>11} {'time x':>7} {'kB up':>7} {'kB down':>8}")
    for t in tasks:
        base = [r for r in out if r["task"] == t and r["drafter"] == "plain-stream"]
        bt, bc = agg(base, "time"), agg(base, "cloud_tokens")
        for d in ("pld", "sm", "olifant"):
            for m in CHUNKS:
                rs_all = [r for r in rows if r["task"] == t and r["drafter"] == d and r["m"] == m]
                for theta in sorted({r["theta"] for r in rs_all}):
                    rs = [r for r in rs_all if r["theta"] == theta]
                    acc = [r["edge_acc"] for r in rs if not math.isnan(r["edge_acc"])]
                    print(f"{t:13} {d:8} {theta:5g} {m:>3} {100 * agg(rs, 'edge_share'):6.1f}"
                          f" {100 * np.mean(acc) if acc else float('nan'):6.1f} {agg(rs, 'first_error'):7.0f}"
                          f" {agg(rs, 'calls'):6.1f} {100 * agg(rs, 'cloud_gen') / agg(rs, 'N'):10.1f}"
                          f" {agg(rs, 'cloud_tokens') / bc:11.1f} {agg(rs, 'time') / bt:7.2f}"
                          f" {agg(rs, 'bytes_up') / 1e3:7.1f} {agg(rs, 'bytes_down') / 1e3:8.1f}")


if __name__ == "__main__":
    main()
