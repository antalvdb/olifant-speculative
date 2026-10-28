"""Second judge for lenient_judge.py: the same blind pairwise comparison (same
instruction text, same pairs, both orders) judged by Mistral Large, a model
family different from both the verifier (Qwen) and the first judge (Claude).

    python scripts/lenient_judge_mistral.py run [main|sweep] [--limit N]
    python scripts/lenient_judge_mistral.py summary [main|sweep]
    python scripts/lenient_judge_mistral.py agree [main|sweep]   # against the Claude judge

Key: MISTRAL_API_KEY from ~/.config/olifant/api-keys.env (read, not sourced).
Output: results/edge_study/lenient_judge_mistral{,_sweep}.jsonl; resumable.
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lenient_judge as J  # noqa: E402

MODEL = "mistral-large-latest"
URL = "https://api.mistral.ai/v1/chat/completions"
# Mistral Large list prices, USD per million tokens (input, output).
PRICE = (2.0, 6.0)
WORKERS = 4


def key():
    m = re.search(r"^MISTRAL_API_KEY=['\"]?([^'\"\s]+)", J.KEYS.read_text(), re.M)
    return m[1]


def out_path(set_name):
    return J.L.STUDY / f"lenient_judge_mistral{'' if set_name == 'main' else '_' + set_name}.jsonl"


def call(prompt, api_key):
    body = json.dumps({
        "model": MODEL, "temperature": 0.0, "random_seed": 42, "max_tokens": 400,
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "verdict", "schema": J.SCHEMA, "strict": True}},
        "messages": [{"role": "user", "content": prompt}]}).encode()
    for attempt in range(8):
        req = urllib.request.Request(URL, body, {"Authorization": f"Bearer {api_key}",
                                                 "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504):
                raise
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2 ** attempt)
    raise RuntimeError("Mistral API kept failing")


def run(set_name, limit=None):
    J.LENIENT, J.SAMPLES = J.SETS[set_name]
    out = out_path(set_name)
    done = {r["custom_id"] for r in map(json.loads, out.open())} if out.exists() else set()
    todo = [p for p in J.pairs() if p[0] not in done][:limit]
    print(f"{len(todo)} pairs to judge ({len(done)} done)", flush=True)
    api_key = key()

    def one(p):
        cid, task, pid, cond, order, u, a, b = p
        res = call(J.INSTRUCTIONS.format(user=u, a=a, b=b), api_key)
        row = {"custom_id": cid, "task": task, "prompt_id": pid, "condition": cond, "order": order,
               "status": "succeeded", "usage": res["usage"]}
        try:
            v = json.loads(res["choices"][0]["message"]["content"])
            w = v["winner"]
            greedy_slot = "A" if order == "greedy-first" else "B"
            row["verdict"] = "tie" if w == "tie" else "greedy" if w == greedy_slot else "other"
            row["reason"] = v["reason"]
        except (ValueError, KeyError) as e:
            row["status"] = f"bad output: {e}"
        return row

    n_in = n_out = 0
    with ThreadPoolExecutor(WORKERS) as ex, out.open("a", encoding="utf-8") as f:
        for i, row in enumerate(ex.map(one, todo), 1):
            f.write(json.dumps(row) + "\n")
            f.flush()
            n_in += row["usage"]["prompt_tokens"]
            n_out += row["usage"]["completion_tokens"]
            if i % 50 == 0 or i == len(todo):
                cost = (n_in * PRICE[0] + n_out * PRICE[1]) / 1e6
                print(f"  {i}/{len(todo)}  {n_in} in, {n_out} out tokens, ~${cost:.2f}", flush=True)


def summary(set_name):
    J.LENIENT, J.SAMPLES = J.SETS[set_name]
    J.OUT = out_path(set_name)
    J.summary()


def kappa(x, y):
    """Cohen's kappa of two equally long label lists."""
    n = len(x)
    po = sum(a == b for a, b in zip(x, y)) / n
    cx, cy = Counter(x), Counter(y)
    pe = sum(cx[l] * cy[l] for l in set(x) | set(y)) / n / n
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def agree(set_name):
    """Per prompt and condition, the combined verdict (both orders) of each judge."""
    suffix = "" if set_name == "main" else "_" + set_name

    def combined(path):
        by = {}
        for r in map(json.loads, path.open()):
            by.setdefault((r["task"], r["condition"], r["prompt_id"]), {})[r["order"]] = r.get("verdict")
        return {k: (v["greedy-first"] if v.get("greedy-first") == v.get("greedy-second") else "tie")
                for k, v in by.items() if v.get("greedy-first") and v.get("greedy-second")}

    c = combined(J.L.STUDY / f"lenient_judge{suffix}.jsonl")
    m = combined(out_path(set_name))
    keys = sorted(set(c) & set(m))
    print(f"{len(keys)} prompt-condition items judged by both; "
          f"agreement {sum(c[k] == m[k] for k in keys) / len(keys):.3f}, "
          f"Cohen's kappa {kappa([c[k] for k in keys], [m[k] for k in keys]):.3f}")
    print("rows Claude, columns Mistral:")
    t = Counter((c[k], m[k]) for k in keys)
    labels = ["other", "tie", "greedy"]
    print(f"{'':8s}" + "".join(f"{l:>8s}" for l in labels))
    for a in labels:
        print(f"{a:8s}" + "".join(f"{t[(a, b)]:8d}" for b in labels))
    # Pooled other/tie/greedy per condition from the two judges side by side.
    print(f"\n{'condition':18s} {'Claude o/t/g':>14s} {'Mistral o/t/g':>14s}")
    for cond in J.SETS[set_name][0] + J.SETS[set_name][1]:
        cc = Counter(c[k] for k in keys if k[1] == cond)
        mm = Counter(m[k] for k in keys if k[1] == cond)
        print(f"{cond:18s} {cc['other']:4d}/{cc['tie']:3d}/{cc['greedy']:3d}   "
              f"{mm['other']:4d}/{mm['tie']:3d}/{mm['greedy']:3d}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    set_name = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "main"
    lim = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    {"run": lambda: run(set_name, lim), "summary": lambda: summary(set_name),
     "agree": lambda: agree(set_name)}[cmd]()
