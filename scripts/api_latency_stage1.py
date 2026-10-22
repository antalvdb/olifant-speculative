"""Stage 1 latency profile for edge drafting with an API verifier.

Measures, against the Hetzner inference API (Qwen3.6-35B-A3B):

  A. Verification-round latency L as a function of context length and draft
     length, with a cold prefix (unique nonce up front) and a warm one
     (identical request repeated). One round = context + continued assistant
     draft + prompt_logprobs=1 + max_tokens=1. Drafts are the true Wikipedia
     continuation, so each round also yields an acceptance length.
  B. Plain streaming: time to first token, gaps between chunks, rate r.
  C. Self-consistency: the model's own temperature-0 continuation fed back as
     the draft, verified 8 times. Should be accepted in full; measures how often
     the top-1 token flips between identical calls. Also compares response size
     for prompt_logprobs=1 against 0.
  D. (--others) Plain streaming on Mistral and Anthropic for comparison of r.

Every request logs elapsed time, bytes sent and received, and usage. Raw rows go
to results/api_probe/stage1_<timestamp>.jsonl; a summary is printed.
See docs/plans/2026-10-20-edge-draft-api-verifier.md.

    HETZNER_API_KEY=... python3 scripts/api_latency_stage1.py [--others]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import statistics as st
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "api_probe"
CORPUS = ROOT / "data" / "dutch_wiki.txt"

HETZNER = ("https://inference.hetzner.com/api/v1", "HETZNER_API_KEY", "Qwen/Qwen3.6-35B-A3B-FP8")
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}
CHARS_PER_TOKEN = 4  # rough; actual prompt_tokens is logged

CONTEXT_TOKENS = [100, 500, 2000, 4000]
DRAFT_TOKENS = [1, 16, 64]
REPS = 4
SELF_PROMPTS = [
    "Explain how a refrigerator keeps food cold.",
    "Describe the water cycle for a school textbook.",
    "Summarise the causes of the French Revolution.",
    "Write a product description for a wooden bicycle.",
    "Explain what a hash table is to a beginner programmer.",
    "Give a short history of the printing press.",
]


HETZNER_INTERVAL = 3.2  # s between requests: the endpoint allows ~20 requests/min
_last_hetzner = [0.0]


def request(url, headers, body, stream=False, retries=4):
    """Pace Hetzner requests and retry 429s; the row records the retry count."""
    for attempt in range(retries + 1):
        if url.startswith(HETZNER[0]):
            wait = _last_hetzner[0] + HETZNER_INTERVAL - time.monotonic()
            if wait > 0:
                time.sleep(wait)
            _last_hetzner[0] = time.monotonic()
        row = _request(url, headers, body, stream)
        if row.get("status") != 429:
            break
        time.sleep(20 * (attempt + 1))
    row["retries"] = attempt
    return row


def _request(url, headers, body, stream=False):
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={**headers, "Content-Type": "application/json"})
    row = {"bytes_up": len(data), "t_start": time.time()}
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            row["status"] = resp.status
            if not stream:
                raw = resp.read()
                row.update(elapsed=time.perf_counter() - t0, bytes_down=len(raw))
                row["json"] = json.loads(raw)
                return row
            ttft, gaps, last, nbytes, text, usage = None, [], None, 0, "", None
            for line in resp:
                nbytes += len(line)
                line = line.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                ev = json.loads(line[5:])
                piece = None
                if "choices" in ev:  # OpenAI-compatible
                    ch = ev["choices"][0] if ev["choices"] else {}
                    piece = (ch.get("delta") or {}).get("content")
                    usage = ev.get("usage") or usage
                elif ev.get("type") == "content_block_delta":  # Anthropic
                    piece = ev["delta"].get("text")
                elif ev.get("type") in ("message_start", "message_delta"):
                    u = ev.get("usage") or (ev.get("message") or {}).get("usage")
                    usage = {**(usage or {}), **(u or {})}
                if piece:
                    now = time.perf_counter()
                    if ttft is None:
                        ttft = now - t0
                    else:
                        gaps.append(now - last)
                    last = now
                    text += piece
            row.update(elapsed=time.perf_counter() - t0, bytes_down=nbytes, ttft=ttft,
                       gaps=gaps, text=text, usage=usage)
            return row
    except urllib.error.HTTPError as e:
        row.update(status=e.code, elapsed=time.perf_counter() - t0,
                   error=e.read().decode(errors="replace")[:500])
    except Exception as e:
        row.update(status=None, elapsed=time.perf_counter() - t0, error=f"{type(e).__name__}: {e}")
    return row


def prompt_logprobs(j):
    return j.get("prompt_logprobs") or ((j.get("choices") or [{}])[0].get("prompt_logprobs"))


def draft_verdict(j, draft):
    """Per draft token: (actual token text, its rank, top-1 token text).

    The continued assistant draft is the tail of the prompt, so walk the prompt
    logprobs backwards until the decoded actual tokens cover the draft text.
    """
    pl = prompt_logprobs(j) or []
    out, covered = [], ""
    for entry in reversed(pl):
        if not entry:
            break
        items = list(entry.values())
        top = min(items, key=lambda x: x["rank"])
        actual = max(items, key=lambda x: x["rank"])  # == top when the draft token is rank 1
        out.append((actual["decoded_token"], actual["rank"], top["decoded_token"]))
        covered = actual["decoded_token"] + covered
        if len(covered) >= len(draft):
            break
    out.reverse()
    return out


def accepted(verdict):
    n = 0
    for _, rank, _ in verdict:
        if rank != 1:
            break
        n += 1
    return n


def wiki_slices(n, chars, seed):
    rnd = random.Random(seed)
    size = CORPUS.stat().st_size
    with CORPUS.open("rb") as f:
        out = []
        for _ in range(n):
            f.seek(rnd.randrange(0, size - chars - 10_000))
            buf = f.read(chars + 10_000).decode("utf-8", errors="ignore")
            buf = buf[buf.find(" ") + 1:]  # start on a word boundary
            out.append(buf)
        return out


def verify_body(model, user_text, draft, logprobs_k=1):
    return {"model": model, "temperature": 0, "max_tokens": 1,
            "messages": [{"role": "user", "content": user_text},
                         {"role": "assistant", "content": draft}],
            "continue_final_message": True, "add_generation_prompt": False,
            "prompt_logprobs": logprobs_k, **NO_THINK}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--others", action="store_true",
                    help="also profile plain streaming on Mistral and Anthropic")
    ap.add_argument("--parts", default="ABC", help="subset of A, B, C to run")
    args = ap.parse_args()
    base, key_env, model = HETZNER
    hz = {"Authorization": f"Bearer {os.environ[key_env]}"}
    url = base + "/chat/completions"
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = dt.datetime.now().strftime("%Y-%m-%d_%H%M")
    path = OUT / f"stage1_{stamp}.jsonl"
    rows = []

    def log(part, row, **meta):
        row = {**row, "part": part, **meta}
        j = row.pop("json", None)
        if j is not None:
            row["usage"] = j.get("usage")
        rows.append(row)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        return j

    # A. Verification rounds: context x draft x cache, shuffled to spread drift.
    cells = []
    for ci, C in enumerate(CONTEXT_TOKENS):
        texts = wiki_slices(REPS + 1, C * CHARS_PER_TOKEN + 64 * CHARS_PER_TOKEN, seed=ci)
        for k in DRAFT_TOKENS:
            for rep, t in enumerate(texts):
                ctx = t[:C * CHARS_PER_TOKEN]
                ctx = ctx[:ctx.rfind(" ")]
                draft = t[len(ctx):len(ctx) + k * CHARS_PER_TOKEN] if k > 1 else t[len(ctx):len(ctx) + 2]
                for cache in ("cold", "warm"):
                    cells.append((C, k, rep, cache, ctx, draft))
    random.Random(0).shuffle(cells)
    warmed = set()
    print(f"A: {len(cells)} verification rounds")
    for C, k, rep, cache, ctx, draft in (cells if "A" in args.parts else []):
        user = "Continue the following text.\n\n" + ctx
        if cache == "cold":
            user = f"[{random.getrandbits(64):016x}] " + user
        elif (C, k, rep) not in warmed:
            request(url, hz, verify_body(model, user, draft))  # warm-up, not logged
            warmed.add((C, k, rep))
        r = request(url, hz, verify_body(model, user, draft))
        j = r.get("json")
        acc = accepted(draft_verdict(j, draft)) if j else None
        log("A", r, ctx_tokens=C, draft_tokens=k, rep=rep, cache=cache, accepted=acc)

    # B. Plain streaming at short and long context.
    print("B: streaming")
    for C in ((100, 2000) if "B" in args.parts else ()):
        for rep, t in enumerate(wiki_slices(5, C * CHARS_PER_TOKEN, seed=100 + C)):
            body = {"model": model, "temperature": 0, "max_tokens": 200, "stream": True,
                    "stream_options": {"include_usage": True},
                    "messages": [{"role": "user", "content":
                                  f"[{random.getrandbits(64):016x}] Continue the following text.\n\n"
                                  + t[:C * CHARS_PER_TOKEN]}], **NO_THINK}
            log("B", request(url, hz, body, stream=True), provider="hetzner", model=model,
                ctx_tokens=C, rep=rep)

    # C. Self-consistency: own continuation as draft, verified 8 times.
    print("C: self-consistency")
    for pi, p in enumerate(SELF_PROMPTS if "C" in args.parts else []):
        g = request(url, hz, {"model": model, "temperature": 0, "max_tokens": 64,
                              "messages": [{"role": "user", "content": p}], **NO_THINK})
        gj = log("C-gen", g, prompt=pi)
        if not gj:
            continue
        draft = gj["choices"][0]["message"]["content"]
        for rep in range(8):
            r = request(url, hz, verify_body(model, p, draft))
            j = r.get("json")
            v = draft_verdict(j, draft) if j else []
            log("C", r, prompt=pi, rep=rep, n_draft=len(v), accepted=accepted(v),
                top1=[x[2] for x in v])
        r = request(url, hz, verify_body(model, p, draft, logprobs_k=0))
        log("C-lp0", r, prompt=pi)

    # D. Other providers, plain streaming only.
    if args.others:
        print("D: other providers")
        others = []
        if os.environ.get("MISTRAL_API_KEY"):
            others.append(("mistral", "https://api.mistral.ai/v1/chat/completions",
                           {"Authorization": f"Bearer {os.environ['MISTRAL_API_KEY']}"},
                           "mistral-small-2603", {}))
        if os.environ.get("ANTHROPIC_API_KEY"):
            ah = {"x-api-key": os.environ["ANTHROPIC_API_KEY"], "anthropic-version": "2023-06-01"}
            others.append(("anthropic", "https://api.anthropic.com/v1/messages", ah,
                           "claude-haiku-4-5", {"temperature": 0}))
            others.append(("anthropic", "https://api.anthropic.com/v1/messages", ah,
                           "claude-haiku-5-5", {"output_config": {"effort": "low"}}))
        for prov, purl, ph, pm, extra in others:
            for C in (100, 2000):
                for rep, t in enumerate(wiki_slices(3, C * CHARS_PER_TOKEN, seed=200 + C)):
                    body = {"model": pm, "max_tokens": 200, "stream": True, **extra,
                            "messages": [{"role": "user", "content":
                                          f"[{random.getrandbits(64):016x}] Continue the following text.\n\n"
                                          + t[:C * CHARS_PER_TOKEN]}]}
                    if prov == "mistral":
                        body["temperature"] = 0
                    log("D", request(purl, ph, body, stream=True), provider=prov, model=pm,
                        ctx_tokens=C, rep=rep)

    summarize(rows)
    print(f"-> {path.relative_to(ROOT)}")


def med(xs):
    xs = [x for x in xs if x is not None]
    return st.median(xs) if xs else float("nan")


def summarize(rows):
    ok = [r for r in rows if r.get("status") == 200]
    bad = [r for r in rows if r.get("status") != 200]
    print(f"\n{len(ok)} ok, {len(bad)} failed" + (f" (e.g. {bad[0].get('error', '')[:120]})" if bad else ""))

    print("\nA. verification round latency, median s [IQR] (n per cell = reps)")
    print(f"{'ctx':>5} {'k':>3}  {'cold':>18}  {'warm':>18}  prompt_tok  kB_up  kB_down  acc")
    for C in CONTEXT_TOKENS:
        for k in DRAFT_TOKENS:
            cell = {}
            for cache in ("cold", "warm"):
                xs = sorted(r["elapsed"] for r in ok if r["part"] == "A"
                            and r["ctx_tokens"] == C and r["draft_tokens"] == k and r["cache"] == cache)
                cell[cache] = (f"{med(xs):.3f} [{xs[0]:.2f}-{xs[-1]:.2f}]" if xs else "-")
            rs = [r for r in ok if r["part"] == "A" and r["ctx_tokens"] == C and r["draft_tokens"] == k]
            pt = med([(r.get("usage") or {}).get("prompt_tokens") for r in rs])
            print(f"{C:>5} {k:>3}  {cell['cold']:>18}  {cell['warm']:>18}  {pt:>10.0f}"
                  f"  {med([r['bytes_up'] for r in rs]) / 1e3:5.1f}  {med([r['bytes_down'] for r in rs]) / 1e3:7.1f}"
                  f"  {med([r['accepted'] for r in rs]):.1f}")

    print("\nB/D. plain streaming: TTFT, rate after first chunk (tok/s from usage), median")
    for prov, m in sorted({(r.get("provider"), r.get("model")) for r in ok if r["part"] in ("B", "D")}):
        for C in (100, 2000):
            rs = [r for r in ok if r["part"] in ("B", "D") and r.get("model") == m and r["ctx_tokens"] == C]
            if not rs:
                continue
            rates = []
            for r in rs:
                u = r.get("usage") or {}
                n = u.get("completion_tokens") or u.get("output_tokens")
                if n and r.get("ttft") and r["elapsed"] > r["ttft"]:
                    rates.append((n - 1) / (r["elapsed"] - r["ttft"]))
            gaps = [g for r in rs for g in r.get("gaps", [])]
            print(f"  {prov:9} {m:28} ctx {C:>5}: ttft {med([r.get('ttft') for r in rs]):.3f} s,"
                  f" rate {med(rates):6.1f} tok/s, chunk gap p50 {med(gaps) * 1e3:5.1f} ms,"
                  f" kB_down/200tok {med([r['bytes_down'] for r in rs]) / 1e3:.1f}")

    print("\nC. self-consistency (own temperature-0 continuation as draft)")
    cs = [r for r in ok if r["part"] == "C"]
    full = sum(r["accepted"] == r["n_draft"] for r in cs)
    print(f"  fully accepted: {full}/{len(cs)}; accepted/draft median "
          f"{med([r['accepted'] for r in cs])}/{med([r['n_draft'] for r in cs])}")
    flips = tot = 0
    for pi in range(len(SELF_PROMPTS)):
        seqs = [r["top1"] for r in cs if r["prompt"] == pi]
        if not seqs:
            continue
        L = min(len(s) for s in seqs)
        for i in range(L):
            tot += 1
            flips += len({s[i] for s in seqs}) > 1
    if tot:
        print(f"  positions whose top-1 differs between identical calls: {flips}/{tot} ({100 * flips / tot:.1f}%)")
    lp1 = med([r["bytes_down"] for r in cs])
    lp0 = med([r["bytes_down"] for r in ok if r["part"] == "C-lp0"])
    print(f"  response size prompt_logprobs=1: {lp1 / 1e3:.1f} kB, =0: {lp0 / 1e3:.1f} kB")


if __name__ == "__main__":
    main()
