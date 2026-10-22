"""Stage 0 capability audit for the Anthropic Messages API.

Companion to api_probe_stage0.py (OpenAI-compatible endpoints). Same
questions, Anthropic request shapes: temperature-0 determinism, logprobs,
assistant prefill (the route to continuing a draft), prompt-cache reporting,
and streaming time to first token. A few small requests per model.

    ANTHROPIC_API_KEY=... python3 scripts/api_probe_stage0_anthropic.py claude-haiku-5-5 claude-haiku-4-5

Results go to results/api_probe/stage0_anthropic_<date>.json.
"""
from __future__ import annotations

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
URL = "https://api.anthropic.com/v1/messages"

PROMPT = (
    "Write a short factual paragraph about the history of the windmill in the "
    "Netherlands."
)
DRAFT = "Windmills have been part of the Dutch landscape since the"
# Long enough to clear every model's minimum cacheable prefix (up to 4096 tokens).
LONG_CONTEXT = " ".join(
    ["The river delta was drained by successive generations of farmers, "
     "who built dikes, dug canals and pumped water out of the polders."] * 220
)


def post(key, body, stream=False):
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), method="POST", headers={
        "x-api-key": key, "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    })
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            if not stream:
                return {"status": resp.status, "elapsed": time.perf_counter() - t0,
                        "json": json.loads(resp.read())}
            ttft, deltas, text, usage = None, 0, "", {}
            for raw in resp:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                ev = json.loads(line[5:])
                if ev.get("type") == "content_block_delta" and ev["delta"].get("type") == "text_delta":
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    deltas += 1
                    text += ev["delta"]["text"]
                elif ev.get("type") == "message_delta":
                    usage = ev.get("usage", {})
            return {"status": resp.status, "elapsed": time.perf_counter() - t0,
                    "ttft": ttft, "deltas": deltas, "text": text, "usage": usage}
    except urllib.error.HTTPError as e:
        return {"status": e.code, "elapsed": time.perf_counter() - t0,
                "error": e.read().decode(errors="replace")[:1000]}
    except Exception as e:
        return {"status": None, "elapsed": time.perf_counter() - t0,
                "error": f"{type(e).__name__}: {e}"}


def text_of(r):
    j = r.get("json") or {}
    return "".join(b.get("text", "") for b in j.get("content", []) if b.get("type") == "text") or None


def summarize(r):
    out = {k: r[k] for k in ("status", "elapsed", "error", "ttft", "deltas") if k in r}
    j = r.get("json") or {}
    for k in ("usage", "model", "stop_reason"):
        if k in j:
            out[k] = j[k]
    return out


def probe(key, model):
    # Newer models drop sampling parameters and can't fully disable thinking at
    # every effort; try temperature 0 first and fall back to the bare request.
    base = {"model": model, "temperature": 0}
    r = post(key, {**base, "max_tokens": 5, "messages": [{"role": "user", "content": "Hi"}]})
    if r["status"] != 200:
        base = {"model": model, "output_config": {"effort": "low"}}
    C = {"temperature_0_accepted": "temperature" in base,
         "temperature_0_probe": summarize(r)}
    user = [{"role": "user", "content": PROMPT}]

    reps = [post(key, {**base, "max_tokens": 120, "messages": user}) for _ in range(3)]
    texts = [text_of(x) for x in reps]
    C["determinism"] = {"runs": [summarize(x) for x in reps], "texts": texts,
                        "identical": len(set(texts)) == 1 and texts[0] is not None}

    r = post(key, {**base, "max_tokens": 10, "messages": user, "logprobs": True})
    C["logprobs"] = summarize(r)

    msgs = user + [{"role": "assistant", "content": DRAFT}]
    r = post(key, {**base, "max_tokens": 30, "messages": msgs})
    C["prefill"] = {**summarize(r), "text": text_of(r)}

    long_msgs = [{"role": "user", "content": [
        {"type": "text", "text": LONG_CONTEXT, "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": "Summarise in one line."}]}]
    a = post(key, {**base, "max_tokens": 20, "messages": long_msgs})
    b = post(key, {**base, "max_tokens": 20, "messages": long_msgs})
    C["prompt_cache"] = {"first": summarize(a), "second": summarize(b)}

    r = post(key, {**base, "max_tokens": 120, "messages": user, "stream": True}, stream=True)
    C["streaming"] = {k: r.get(k) for k in ("status", "elapsed", "ttft", "deltas", "usage", "error")}
    out_tok = (r.get("usage") or {}).get("output_tokens")
    if r.get("ttft") and out_tok and r["elapsed"] > r["ttft"]:
        C["streaming"]["tokens_per_s_after_first"] = (out_tok - 1) / (r["elapsed"] - r["ttft"])
    return C


def main():
    key = os.environ.get("ANTHROPIC_API_KEY") or sys.exit("Set ANTHROPIC_API_KEY.")
    models = sys.argv[1:] or ["claude-haiku-5-5"]
    res = {"date": dt.datetime.now().isoformat(timespec="seconds"), "models": {}}
    for m in models:
        C = res["models"][m] = probe(key, m)
        s, pc = C["streaming"], C["prompt_cache"]["second"].get("usage", {})
        print(f"{m}")
        print(f"  temperature 0 accepted: {C['temperature_0_accepted']}")
        print(f"  determinism identical:  {C['determinism']['identical']}")
        print(f"  logprobs:               {C['logprobs']['status']} {(C['logprobs'].get('error') or '')[:160]}")
        print(f"  prefill:                {C['prefill']['status']} {(C['prefill'].get('error') or C['prefill'].get('text') or '')[:160]!r}")
        print(f"  cache read 2nd call:    {pc.get('cache_read_input_tokens')} "
              f"(t {C['prompt_cache']['first'].get('elapsed', 0):.2f} -> {C['prompt_cache']['second'].get('elapsed', 0):.2f} s)")
        print(f"  streaming ttft={s.get('ttft')} rate={s.get('tokens_per_s_after_first')}")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"stage0_anthropic_{dt.date.today().isoformat()}.json"
    path.write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"-> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
