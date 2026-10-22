"""Stage 0 capability audit for edge drafting with an API verifier.

Checks, per endpoint, whether the API offers what cloud verification of edge
drafts needs: deterministic temperature-0 output, logprobs on generated and on
prompt tokens, assistant-prefix continuation, the combined verification
primitive (continued assistant draft + prompt logprobs + max_tokens=1),
prompt-cache reporting, predicted outputs, and streaming time to first token.
About 12 small requests per endpoint, public text only. See
docs/plans/2026-10-20-edge-draft-api-verifier.md.

    MISTRAL_API_KEY=... python3 scripts/api_probe_stage0.py mistral --model mistral-small-2506
    HETZNER_API_KEY=... python3 scripts/api_probe_stage0.py hetzner

Results go to results/api_probe/stage0_<endpoint>_<date>.json. Every check
records the HTTP status, the error text if any, the elapsed time, and the raw
fields it looked at, so an unsupported parameter shows up as data, not a crash.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "api_probe"

ENDPOINTS = {
    "mistral": {
        "base_url": "https://api.mistral.ai/v1",
        "key_env": "MISTRAL_API_KEY",
        "model": "mistral-small-latest",
        "extra": {},
    },
    "hetzner": {
        "base_url": "https://inference.hetzner.com/api/v1",
        "key_env": "HETZNER_API_KEY",
        "model": "Qwen/Qwen3.6-35B-A3B-FP8",
        # Qwen3 thinking defaults on and burns the token budget.
        "extra": {"chat_template_kwargs": {"enable_thinking": False}},
    },
}

PROMPT = (
    "Write a short factual paragraph about the history of the windmill in the "
    "Netherlands."
)
DRAFT = "Windmills have been part of the Dutch landscape since the"
# Long public-domain-style context for the cache check (repeated filler is fine:
# the point is the token count, not the content).
LONG_CONTEXT = " ".join(
    ["The river delta was drained by successive generations of farmers, "
     "who built dikes, dug canals and pumped water out of the polders."] * 60
)


def post(cfg, key, path, body, stream=False):
    url = cfg["base_url"] + path
    data = json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST", headers={
        "Authorization": f"Bearer {key}", "Content-Type": "application/json",
    })
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            if not stream:
                payload = json.loads(resp.read())
                return {"status": resp.status, "elapsed": time.perf_counter() - t0,
                        "json": payload}
            ttft, chunks, text = None, 0, ""
            for raw in resp:
                line = raw.decode().strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                chunk = json.loads(line[5:])
                delta = (chunk.get("choices") or [{}])[0].get("delta", {}).get("content")
                if delta:
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks += 1
                    text += delta
            return {"status": resp.status, "elapsed": time.perf_counter() - t0,
                    "ttft": ttft, "chunks": chunks, "text": text}
    except urllib.error.HTTPError as e:
        return {"status": e.code, "elapsed": time.perf_counter() - t0,
                "error": e.read().decode(errors="replace")[:2000]}
    except Exception as e:  # network errors, timeouts, bad JSON
        return {"status": None, "elapsed": time.perf_counter() - t0,
                "error": f"{type(e).__name__}: {e}"}


def get(cfg, key, path):
    req = urllib.request.Request(cfg["base_url"] + path,
                                 headers={"Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return {"status": resp.status, "json": json.loads(resp.read())}
    except urllib.error.HTTPError as e:
        return {"status": e.code, "error": e.read().decode(errors="replace")[:2000]}


def chat_body(cfg, model, messages, max_tokens, **extra):
    body = {"model": model, "messages": messages, "temperature": 0,
            "max_tokens": max_tokens}
    body.update(cfg["extra"])
    body.update(extra)
    return body


def text_of(r):
    try:
        return r["json"]["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        return None


def summarize(r, keep=("usage", "model")):
    """Keep status, timing, error and a few top-level fields; drop bulk."""
    out = {k: r[k] for k in ("status", "elapsed", "error", "ttft", "chunks") if k in r}
    j = r.get("json") or {}
    for k in keep:
        if k in j:
            out[k] = j[k]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("endpoint", choices=ENDPOINTS)
    ap.add_argument("--model")
    args = ap.parse_args()
    cfg = ENDPOINTS[args.endpoint]
    key = os.environ.get(cfg["key_env"])
    if not key:
        sys.exit(f"Set {cfg['key_env']}.")
    model = args.model or cfg["model"]
    user = [{"role": "user", "content": PROMPT}]
    res = {"endpoint": args.endpoint, "base_url": cfg["base_url"], "model": model,
           "date": dt.datetime.now().isoformat(timespec="seconds"), "checks": {}}
    C = res["checks"]

    # Model list (aliases matter for Mistral).
    m = get(cfg, key, "/models")
    C["models"] = {"status": m["status"], "error": m.get("error"),
                   "ids": [x.get("id") for x in (m.get("json") or {}).get("data", [])]}

    # 1. Temperature-0 determinism, plus the seed parameter each API uses.
    seed = {"random_seed": 42} if args.endpoint == "mistral" else {"seed": 42}
    reps = [post(cfg, key, "/chat/completions",
                 chat_body(cfg, model, user, 60, **seed)) for _ in range(3)]
    texts = [text_of(r) for r in reps]
    C["determinism"] = {"runs": [summarize(r) for r in reps], "texts": texts,
                        "identical": len(set(texts)) == 1 and texts[0] is not None}

    # 2. Logprobs on generated tokens.
    r = post(cfg, key, "/chat/completions",
             chat_body(cfg, model, user, 10, logprobs=True, top_logprobs=1))
    lp = ((r.get("json") or {}).get("choices") or [{}])[0].get("logprobs")
    C["gen_logprobs"] = {**summarize(r), "logprobs_present": lp is not None,
                         "sample": json.dumps(lp)[:800] if lp else None}

    # 3. Assistant-prefix continuation.
    if args.endpoint == "mistral":
        msgs = user + [{"role": "assistant", "content": DRAFT, "prefix": True}]
        r = post(cfg, key, "/chat/completions", chat_body(cfg, model, msgs, 20))
    else:
        msgs = user + [{"role": "assistant", "content": DRAFT}]
        r = post(cfg, key, "/chat/completions",
                 chat_body(cfg, model, msgs, 20, continue_final_message=True,
                           add_generation_prompt=False))
    C["prefix_continuation"] = {**summarize(r), "text": text_of(r)}

    # 4. Prompt logprobs on chat (vLLM extension), and the full verification
    #    primitive: continued assistant draft, prompt logprobs, one new token.
    r = post(cfg, key, "/chat/completions",
             chat_body(cfg, model, user, 1, prompt_logprobs=1))
    j = r.get("json") or {}
    pl = j.get("prompt_logprobs") or (j.get("choices") or [{}])[0].get("prompt_logprobs")
    C["chat_prompt_logprobs"] = {**summarize(r), "present": pl is not None,
                                 "n_positions": len(pl) if pl else None,
                                 "tail_sample": json.dumps(pl[-3:])[:1200] if pl else None}
    if args.endpoint == "mistral":
        msgs = user + [{"role": "assistant", "content": DRAFT, "prefix": True}]
        extra = {"prompt_logprobs": 1}
    else:
        msgs = user + [{"role": "assistant", "content": DRAFT}]
        extra = {"prompt_logprobs": 1, "continue_final_message": True,
                 "add_generation_prompt": False}
    r = post(cfg, key, "/chat/completions", chat_body(cfg, model, msgs, 1, **extra))
    j = r.get("json") or {}
    pl = j.get("prompt_logprobs") or (j.get("choices") or [{}])[0].get("prompt_logprobs")
    C["verify_primitive"] = {**summarize(r), "present": pl is not None,
                             "next_token": text_of(r),
                             "tail_sample": json.dumps(pl[-12:])[:3000] if pl else None}

    # 5. Legacy /completions with echo + logprobs (another route to prompt scores).
    r = post(cfg, key, "/completions",
             {"model": model, "prompt": PROMPT + "\n\n" + DRAFT, "max_tokens": 1,
              "temperature": 0, "echo": True, "logprobs": 1})
    j = r.get("json") or {}
    lp = (j.get("choices") or [{}])[0].get("logprobs")
    C["completions_echo"] = {**summarize(r), "logprobs_present": lp is not None,
                             "sample": json.dumps(lp)[:1200] if lp else None}

    # 6. Prompt caching: the same long prompt twice; look at usage + timing.
    long_msgs = [{"role": "user", "content": LONG_CONTEXT + "\n\nSummarise in one line."}]
    a = post(cfg, key, "/chat/completions", chat_body(cfg, model, long_msgs, 5))
    b = post(cfg, key, "/chat/completions", chat_body(cfg, model, long_msgs, 5))
    C["prompt_cache"] = {"first": summarize(a), "second": summarize(b)}

    # 7. Predicted outputs (server-side speculation on a client prediction).
    pred = "Windmills have been part of the Dutch landscape since the thirteenth century."
    r = post(cfg, key, "/chat/completions",
             chat_body(cfg, model, user, 60,
                       prediction={"type": "content", "content": pred}))
    C["predicted_outputs"] = {**summarize(r), "text": text_of(r)}

    # 8. Streaming: time to first token and chunk count for 60 tokens.
    r = post(cfg, key, "/chat/completions",
             chat_body(cfg, model, user, 60, stream=True), stream=True)
    C["streaming"] = {k: r.get(k) for k in ("status", "elapsed", "ttft", "chunks", "error")}
    if r.get("ttft") and r.get("chunks"):
        C["streaming"]["chunks_per_s_after_first"] = (
            (r["chunks"] - 1) / (r["elapsed"] - r["ttft"]) if r["elapsed"] > r["ttft"] else None)

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"stage0_{args.endpoint}_{dt.date.today().isoformat()}.json"
    path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")

    def ok(c):
        return c.get("status") == 200 and not c.get("error")
    print(f"{args.endpoint}  model={model}  -> {path.relative_to(ROOT)}")
    print(f"  determinism identical: {C['determinism']['identical']}")
    print(f"  gen logprobs:          {C['gen_logprobs']['logprobs_present']} ({C['gen_logprobs']['status']})")
    print(f"  prefix continuation:   {ok(C['prefix_continuation'])} -> {C['prefix_continuation'].get('text')!r}")
    print(f"  chat prompt_logprobs:  {C['chat_prompt_logprobs']['present']} ({C['chat_prompt_logprobs']['status']})")
    print(f"  verify primitive:      {C['verify_primitive']['present']} ({C['verify_primitive']['status']})")
    print(f"  /completions echo:     {C['completions_echo']['logprobs_present']} ({C['completions_echo']['status']})")
    print(f"  cache usage 2nd call:  {C['prompt_cache']['second'].get('usage')}")
    print(f"  predicted outputs:     {ok(C['predicted_outputs'])} ({C['predicted_outputs']['status']})")
    s = C["streaming"]
    print(f"  streaming ttft={s.get('ttft')} chunks={s.get('chunks')} rate={s.get('chunks_per_s_after_first')}")


if __name__ == "__main__":
    main()
