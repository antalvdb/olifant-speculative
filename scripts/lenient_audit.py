"""How bad is a non-top-1 token? Audit of lenient and sampled outputs.

For every output of lenient_live.jsonl (the original and guarded rules) and
lenient_sampling_ref.jsonl, one teacher-forced Qwen2.5-7B pass over prompt plus
output gives the verifier distribution at each output position. At every
position where the emitted token is not the verifier's top-1 (a deviation):

  rank       of the emitted token (2, 3, 4-5, 6-10, >10)
  ratio      p(token) / p(top-1): near-tie >= 0.5, 0.1-0.5, < 0.1
  entropy    of the verifier distribution (nats); compared with all positions
  rep        the 4-gram the token ends already occurs in the output before it
  copy       ... or in the prompt (copying the input, e.g. a typo)

Text measures per output (no model): rep4 = share of output 4-grams (tokens)
seen earlier in the output, distinct2 = distinct word bigrams / bigrams, and
for the correction tasks typos fixed / other words kept (lenient_live_typos).

Teacher-forced numerics differ slightly from the live passes (one wide pass
instead of rounds), so a few deviations may appear or vanish at near-ties.

    python scripts/lenient_audit.py           # audit (resumable)
    python scripts/lenient_audit.py --summary

Output: results/edge_study/lenient_audit.jsonl.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lenient_live as L  # noqa: E402
import lenient_live_typos as T  # noqa: E402

SOURCES = {"live": L.OUT, "sample": L.STUDY / "lenient_sampling_ref.jsonl"}
OUT = L.STUDY / "lenient_audit.jsonl"
RANKS = [(2, 2, "2"), (3, 3, "3"), (4, 5, "4-5"), (6, 10, "6-10"), (11, 10**9, ">10")]


def ngrams(seq, n):
    return [tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)]


def rep4(tokens):
    seen, rep = set(), 0
    grams = ngrams(tokens, 4)
    for g in grams:
        rep += g in seen
        seen.add(g)
    return rep / max(len(grams), 1)


def distinct2(text):
    grams = ngrams(text.split(), 2)
    return len(set(grams)) / max(len(grams), 1)


def audit(ver, prompt_ids, out):
    torch = ver.torch
    n = len(prompt_ids)
    with torch.no_grad():
        x = torch.tensor([prompt_ids + out], device="mps")
        lg = ver.model(x).logits[0, n - 1:n - 1 + len(out)].float()
    lp = torch.log_softmax(lg, -1)
    ent = -(lp.exp() * lp).sum(-1)
    tok = torch.tensor(out, device="mps")
    lp_tok = lp.gather(1, tok[:, None])[:, 0]
    rank = (lp > lp_tok[:, None]).sum(-1) + 1
    lp_tok, rank, ent = lp_tok.tolist(), rank.tolist(), ent.tolist()
    lp_max = lp.max(-1).values.tolist()
    del lp, lg
    prompt_grams = set(ngrams(prompt_ids, 4))
    a = defaultdict(float)
    a["positions"] = len(out)
    a["ent_all"] = sum(ent)
    for i, (r, lt, lm, e) in enumerate(zip(rank, lp_tok, lp_max, ent)):
        if r == 1:
            continue
        a["dev"] += 1
        a["ent_dev"] += e
        a["rank_" + next(lab for lo, hi, lab in RANKS if lo <= r <= hi)] += 1
        ratio = math.exp(lt - lm)
        a["ratio_tie" if ratio >= 0.5 else "ratio_mid" if ratio >= 0.1 else "ratio_low"] += 1
        g = tuple(out[max(0, i - 3):i + 1])
        if len(g) == 4 and g in set(ngrams(out[:i], 4)):
            a["rep"] += 1
        elif len(g) == 4 and g in prompt_grams:
            a["copy"] += 1
    ver.release()
    return dict(a)


def key(src, r):
    return (src, r["task"], r["prompt_id"], r["drafter"], r["rule"])


def run():
    rows = [(s, json.loads(l)) for s, p in SOURCES.items() if p.exists() for l in p.open()]
    done = set()
    if OUT.exists():
        done = {tuple(r["key"]) for r in map(json.loads, OUT.open())}
    todo = [(s, r) for s, r in rows if key(s, r) not in done]
    print(f"{len(todo)} outputs to audit", flush=True)
    if not todo:
        return
    users = {(p["task"], p["prompt_id"]): p["user"] for p in L.load_prompts(10)}
    ver = L.Verifier()
    for i, (s, r) in enumerate(todo):
        a = audit(ver, ver.chat_ids(users[(r["task"], r["prompt_id"])]), r["tokens"])
        row = {"key": list(key(s, r)), **a, "rep4": rep4(r["tokens"]),
               "distinct2": distinct2(r["text"]), "mean_logprob": r["mean_logprob"],
               "sim_greedy": r["sim_greedy"], "tau": r.get("tau")}
        if r["task"].startswith("correct"):
            row["fixed"], row["kept"], _ = T.score(r["task"], r["prompt_id"], r["text"])
        with OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if i % 50 == 0:
            print(f"  {i}/{len(todo)}", flush=True)


def summary():
    rows = [json.loads(l) for l in OUT.open()]
    agg = defaultdict(lambda: defaultdict(float))
    for r in rows:
        src, task, _, drafter, rule = r["key"]
        if src == "sample":
            rule = rule.rsplit("-s", 1)[0]  # pool the seeds
        a = agg[(task, drafter, rule)]
        a["n"] += 1
        for k, v in r.items():
            if isinstance(v, (int, float)) and v is not None and k != "key":
                a[k] += v
    cols = ["dev%", "tie", "mid", "low", "r2-3", "r>5", "H dev", "H all", "rep", "copy",
            "rep4", "dist2", "lp", "tau", "fixed", "kept"]
    print("dev% = non-top-1 tokens; tie/mid/low = share of deviations with p/p_top1 >= .5, "
          ".1-.5, < .1; r2-3, r>5 = rank shares; H = mean entropy at deviations / all "
          "positions; rep/copy = deviations repeating own 4-gram / copying a prompt 4-gram; "
          "rep4 = repeated 4-gram share; dist2 = distinct word bigrams; lp = mean log-prob")
    for t in L.TASKS:
        keys = sorted(k for k in agg if k[0] == t)
        if not keys:
            continue
        print(f"\n== {t} ==\n{'drafter':12s} {'rule':17s} {'n':>3s} " + " ".join(f"{c:>6s}" for c in cols))
        for k in keys:
            a, n = agg[k], agg[k]["n"]
            d = max(a["dev"], 1)
            vals = [100 * a["dev"] / a["positions"], a["ratio_tie"] / d, a["ratio_mid"] / d,
                    a["ratio_low"] / d, (a["rank_2"] + a["rank_3"]) / d,
                    (a["rank_6-10"] + a["rank_>10"]) / d, a["ent_dev"] / d,
                    a["ent_all"] / a["positions"], a["rep"] / d, a["copy"] / d,
                    a["rep4"] / n, a["distinct2"] / n, a["mean_logprob"] / n,
                    a["tau"] / n if a["tau"] else float("nan"),
                    a["fixed"] / n if "fixed" in a else float("nan"),
                    a["kept"] / n if "kept" in a else float("nan")]
            print(f"{k[1]:12s} {k[2]:17s} {int(n):3d} " + " ".join(f"{v:6.3f}" if abs(v) < 10 else f"{v:6.1f}" for v in vals))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    summary() if args.summary else run()


if __name__ == "__main__":
    main()
