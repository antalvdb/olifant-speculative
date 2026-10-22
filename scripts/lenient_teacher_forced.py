"""Teacher-forced pass for lenient (non-exact) draft acceptance.

The papers accept a draft token only if it equals the verifier's greedy token.
This measures how much more would be accepted under looser rules, without
generating anything: one forward pass of the verifier (Qwen2.5-7B-Instruct,
fp16, MPS) over prompt + its own greedy output from step 1 gives its
distribution at every output position; at each position the drafters propose a
next token from the same context, and we record where that token sits in the
verifier's distribution.

Drafters: prompt lookup (most recent match, up to order 8), session memory
(recency-weighted n-grams), Olifant IGTree (Mistral tokenizer; its predicted
piece is mapped to the first Qwen token of its text, and so is each class of its
distribution).

Acceptance rules evaluated per position (a drafter that abstains is rejected):
  exact          rank 1 (the papers' rule)
  rank<=r        r in 2, 3, 5, 10
  p>=theta       absolute probability
  p>=alpha*p1    relative to the verifier's top token
  typical        Medusa's typical acceptance: p > min(eps, delta * exp(-H))
  spec-T         expected acceptance of lossless speculative sampling at
                 temperature T: p_T(x) for a point-mass drafter, and
                 sum min(p_T, q) for Olifant's class distribution

Caveat: rates are along the verifier's greedy path. Once a non-top-1 token is
accepted, real decoding leaves that path, so these are per-token estimates, not
end-to-end throughput or quality.

    python scripts/lenient_teacher_forced.py            # compute (resumable)
    python scripts/lenient_teacher_forced.py --summary  # tables only

Output: results/edge_study/lenient_tf.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

STUDY = ROOT / "results" / "edge_study"
OUT = STUDY / "lenient_tf.jsonl"
OLI_CACHE = STUDY / "lenient_tf_olifant.json"
GREEDY_RUNS = ["step1_hf-qwen7b.jsonl", "step1_hf-qwen7b-rerun.jsonl"]  # later wins
REFS = ROOT / "results" / "api_probe" / "stage2_refs_hetzner.jsonl"
MODEL = "Qwen/Qwen2.5-7B-Instruct"
TASKS = ["general_text", "legal", "rewrite", "correct_en", "correct_nl"]
TEMPS = [1.0, 0.7]
OLIFANT_IBASE = {"general_text": "olifant-wikitext", "rewrite": "olifant-wikitext",
                 "legal": "olifant-eurlex", "correct_en": "olifant-wikitext",
                 "correct_nl": "olifant-dutch-wiki"}
DRAFTERS = ["pld", "sm", "olifant"]


def greedy_rows():
    rows = {}
    for name in GREEDY_RUNS:
        for l in (STUDY / name).open():
            r = json.loads(l)
            if r["condition"] == "server-greedy":
                rows[(r["task"], r["prompt_id"])] = r
    users = {(r["task"], r["prompt_id"]): r["user"] for r in map(json.loads, REFS.open())}
    out = []
    for key in sorted(rows, key=lambda k: (TASKS.index(k[0]), k[1])):
        r = rows[key]
        out.append({"task": key[0], "prompt_id": key[1], "user": users[key], "gen": r["tokens"]})
    return out


def point_drafters(prompt_ids, gen):
    from replay_stage2 import IncLookup, IncSessionMemory

    sm, pl = IncSessionMemory(), IncLookup()
    for t in prompt_ids:
        sm.append(t)
        pl.append(t)
    out = {"pld": [], "sm": []}
    for t in gen:
        out["pld"].append(pl.predict()[0])
        out["sm"].append(sm.predict()[0])
        sm.append(t)
        pl.append(t)
    return out


def first_qwen_id(qtok, text):
    ids = qtok.encode(text, add_special_tokens=False) if text else []
    return ids[0] if ids else None


def olifant_drafts(rows, qtok):
    """Per row: list of (qwen id or None, {qwen id: q}) per output position."""
    from olifant_speculative.draft_models.olifant import OlifantDraftModel

    out = {}
    by_ibase = defaultdict(list)
    for r in rows:
        by_ibase[OLIFANT_IBASE[r["task"]]].append(r)
    for ibase, rs in by_ibase.items():
        cfg = json.loads((ROOT / "models" / ibase / "olifant_config.json").read_text())
        has_dist = cfg.get("distribution", True)
        model = OlifantDraftModel(str(ROOT / "models" / ibase), with_distributions=has_dist)
        mtok = model.tokenizer
        for r in rs:
            preds = []
            for i in range(len(r["gen"])):
                text = qtok.decode(r["gen"][:i])
                pieces = mtok.tokenize((r["user"] + "\n" + text)[-120:])
                if has_dist:
                    label, dist = model.predict_dist(pieces)
                else:
                    label, dist = model.predict_next(pieces), {}
                x = first_qwen_id(qtok, label.replace("▁", " ") if label else None)
                q = defaultdict(float)
                for lab, w in dist.items():
                    j = first_qwen_id(qtok, lab.replace("▁", " "))
                    if j is not None:
                        q[j] += w
                preds.append((x, dict(q)))
            out[(r["task"], r["prompt_id"])] = preds
            print(f"  olifant {ibase} {r['task']} {r['prompt_id']}", flush=True)
        model.close()
    return out


def compute():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    rows = greedy_rows()
    done = set()
    if OUT.exists():
        done = {(r["task"], r["prompt_id"]) for r in map(json.loads, OUT.open())}
    rows = [r for r in rows if (r["task"], r["prompt_id"]) not in done]
    print(f"{len(rows)} prompts to do ({len(done)} done)", flush=True)
    if not rows:
        return
    qtok = AutoTokenizer.from_pretrained(MODEL)
    # Olifant first (CPU only, one timblserver at a time), then the verifier.
    oli = {}
    if OLI_CACHE.exists():
        oli = {tuple(k.split("|")): [(x, {int(j): w for j, w in q.items()}) for x, q in v]
               for k, v in json.loads(OLI_CACHE.read_text()).items()}
    missing = [r for r in rows if (r["task"], r["prompt_id"]) not in oli]
    if missing:
        oli.update(olifant_drafts(missing, qtok))
        OLI_CACHE.write_text(json.dumps({"|".join(k): v for k, v in oli.items()}))
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float16, device_map="mps").eval()
    for r in rows:
        prompt_ids = list(qtok.apply_chat_template(
            [{"role": "user", "content": r["user"]}], add_generation_prompt=True,
            return_dict=False))
        gen = r["gen"]
        ids = prompt_ids + gen
        with torch.no_grad():
            logits = model(torch.tensor([ids], device="mps")).logits[0]
        # Row i predicts gen[i].
        lg = logits[len(prompt_ids) - 1: len(ids) - 1].float()
        logp = {T: torch.log_softmax(lg / T, -1) for T in TEMPS}
        p1 = logp[1.0].exp()
        ent = (-(p1 * logp[1.0]).sum(-1)).tolist()
        top1 = p1.max(-1).values.tolist()
        gold_rank = ((lg > lg.gather(1, torch.tensor(gen, device="mps")[:, None])).sum(-1) + 1).tolist()
        drafts = point_drafters(prompt_ids, gen)
        drafts["olifant"] = [x for x, _ in oli[(r["task"], r["prompt_id"])]]
        rec = {"task": r["task"], "prompt_id": r["prompt_id"], "n": len(gen),
               "p1": top1, "H": ent, "gold_rank": gold_rank}
        for d in DRAFTERS:
            xs = drafts[d]
            idx = torch.tensor([x if x is not None else 0 for x in xs], device="mps")[:, None]
            rank = ((lg > lg.gather(1, idx)).sum(-1) + 1).tolist()
            rec[d] = {"has": [x is not None for x in xs],
                      "rank": [k if x is not None else None for k, x in zip(rank, xs)],
                      **{f"p{T}": [v if x is not None else None
                                   for v, x in zip(logp[T].gather(1, idx)[:, 0].exp().tolist(), xs)]
                         for T in TEMPS}}
        # Lossless speculative sampling with Olifant's class distribution.
        ov = {T: [] for T in TEMPS}
        for i, (_, q) in enumerate(oli[(r["task"], r["prompt_id"])]):
            for T in TEMPS:
                if not q:
                    ov[T].append(None)
                    continue
                ks = torch.tensor(list(q), device="mps")
                pv = logp[T][i, ks].exp().tolist()
                ov[T].append(sum(min(a, b) for a, b in zip(pv, q.values())))
        rec["olifant"].update({f"overlap{T}": ov[T] for T in TEMPS})
        with OUT.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"  verifier {r['task']} {r['prompt_id']}: gold rank 1 at "
              f"{sum(g == 1 for g in gold_rank) / len(gold_rank):.3f}", flush=True)


RULES = ([("exact", lambda d, i, rec: d["rank"][i] == 1)]
         + [(f"rank<={k}", (lambda k: lambda d, i, rec: d["rank"][i] <= k)(k)) for k in (2, 3, 5, 10)]
         + [(f"p>={t:g}", (lambda t: lambda d, i, rec: d["p1.0"][i] >= t)(t)) for t in (0.3, 0.1, 0.05)]
         + [(f"p>={a:g}*p1", (lambda a: lambda d, i, rec: d["p1.0"][i] >= a * rec["p1"][i])(a))
            for a in (0.5, 0.3, 0.1)]
         # Medusa defaults: posterior_threshold 0.09, posterior_alpha 0.3.
         + [("typical", lambda d, i, rec: d["p1.0"][i] > min(0.09, 0.3 * math.exp(-rec["H"][i])))])


def summary():
    recs = [json.loads(l) for l in OUT.open()]
    gold = sum(sum(g == 1 for g in r["gold_rank"]) for r in recs) / sum(r["n"] for r in recs)
    print(f"{len(recs)} prompts; sanity: verifier greedy token is rank 1 under teacher forcing at {gold:.3f}")
    cols = TASKS + ["all"]
    for d in DRAFTERS:
        print(f"\n== {d} ==  share of output positions accepted (abstaining = rejected)")
        print(f"{'rule':12s}" + "".join(f"{c:>13s}" for c in cols))
        acc = defaultdict(lambda: defaultdict(float))
        for r in recs:
            dr = r[d]
            for i in range(r["n"]):
                for key in (r["task"], "all"):
                    a = acc[key]
                    a["n"] += 1
                    if not dr["has"][i]:
                        continue
                    a["coverage"] += 1
                    for name, rule in RULES:
                        a[name] += rule(dr, i, r)
                    for T in TEMPS:
                        a[f"spec-T{T:g}"] += dr[f"p{T}"][i]
                        if d == "olifant" and dr[f"overlap{T}"][i] is not None:
                            a[f"spec-T{T:g} q"] += dr[f"overlap{T}"][i]
        names = ["coverage"] + [n for n, _ in RULES] + [f"spec-T{T:g}" for T in TEMPS]
        if d == "olifant":
            names += [f"spec-T{T:g} q" for T in TEMPS]
        for name in names:
            print(f"{name:12s}" + "".join(f"{acc[c][name] / acc[c]['n']:13.3f}" if acc[c]["n"] else f"{'':13s}"
                                          for c in cols))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if not args.summary:
        compute()
    summary()


if __name__ == "__main__":
    main()
