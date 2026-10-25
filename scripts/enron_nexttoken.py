"""Next-token prediction accuracy on the authors' real emails (paper C, quality proxy).

As in Stoop and van den Bosch (2014, EACL), a predictor is tested on the
person's own text: at every position of the author's real continuation, given
the true text so far, is the predicted next token the author's? Accuracy on
the author's text measures how well a system captures their language.

Predictors, all on the real continuation of the 120 test openings, with
trailing signatures and sign-offs stripped (enron_signatures.strip):

  verifiers  plain Qwen (base), Qwen with five of the author's emails in the
             prompt (style), the per-author LoRA adapters (lora, lora60);
             accuracy at rank 1 and within the top 3, mean log-prob
  drafters   the first token proposed by prompt lookup, then a memory:
               own      the author's history (signatures stripped)
               other    another author's 1000 latest emails (as in the pilot)
               socio    the sociolect: emails by the author's correspondents
                        (written to >= 3 times and received from >= 3 times
                        before the test period), capped at the size of own
               own+socio, own+random  the author's history plus the sociolect,
                        or plus emails of random other senders of the same
                        size (control, as the 2014 paper's random feeds)
             hit rate = share of positions where the proposal is the author's
             token (no proposal counts as a miss)
  combined   verifier plus drafter under a lenient rule (lenient_live.accept):
             the drafter's proposal replaces the verifier's top-1 token if the
             rule accepts it (ratio>=0.5/0.2/0.1, typical); exact = verifier

    python scripts/enron_nexttoken.py prepare   # sociolects, proposals (CPU)
    python scripts/enron_nexttoken.py score     # verifier passes (GPU)
    python scripts/enron_nexttoken.py summary

Output: results/edge_study/enron_nt_{proposals,scores}.jsonl, enron_nt_socio.json.
"""
from __future__ import annotations

import glob
import json
import math
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import enron_personal_pilot as E  # noqa: E402
import enron_signatures as S  # noqa: E402
import lenient_live as L  # noqa: E402
from olifant_speculative.draft_models.prompt_lookup_ref import PromptLookupRefDraftModel  # noqa: E402

PROPOSALS = L.STUDY / "enron_nt_proposals.jsonl"
SCORES = L.STUDY / "enron_nt_scores.jsonl"
SOCIO = L.STUDY / "enron_nt_socio.json"
MEMS = ["own", "other", "socio", "own+socio", "own+random"]
DRAFTERS = ["pld"] + [f"pld+{m}" for m in MEMS]
VERIFIERS = ["base", "style", "lora", "lora60"]
RULES = ["ratio>=0.5", "ratio>=0.2", "ratio>=0.1", "typical"]
MIN_MAIL = 3  # correspondents: written to and received from at least this often


def corpus():
    import pandas as pd

    fs = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/datasets--corbt--enron-emails"
                              "/snapshots/*/data/*.parquet")))
    return pd.concat([pd.read_parquet(f, columns=["from", "to", "date", "body"]) for f in fs])


def mail_docs(rows, tok, cap, seen):
    """Cleaned, deduplicated bodies of rows (in the given order) up to cap tokens."""
    docs, n = [], 0
    for body in rows:
        b = E.clean(body)
        key = " ".join(b.split())
        if len(key.split()) < 5 or key in seen:
            continue
        seen.add(key)
        ids = tok.encode(b, add_special_tokens=False)
        docs.append(ids)
        n += len(ids)
        if n >= cap:
            break
    return docs, n


def prepare():
    import pandas as pd
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(L.MODEL)
    data = {r["author"]: r for r in map(json.loads, E.EMAILS.open())}
    targets = {(t["author"], t["i"]): t for t in map(json.loads, E.TARGETS.open()) if t["kind"] == "real"}
    df = corpus()
    df["date"] = pd.to_datetime(df["date"], utc=True)
    socio_info = {}
    pld = PromptLookupRefDraftModel(3, "recent")
    rows = []
    for a in E.AUTHORS:
        addr = f"{a}@enron.com"
        cutoff = pd.Timestamp(data[a]["test"][0]["date"])
        before = df[df["date"] < cutoff]
        sent = Counter(x for to in before[before["from"] == addr]["to"] for x in to)
        recv = Counter(before[before["to"].apply(lambda to: addr in to)]["from"])
        corr = {x for x in sent if x != addr and sent[x] >= MIN_MAIL and recv[x] >= MIN_MAIL}
        bp = S.boilerplate(data[a]["history"])
        own = [tok.encode(S.strip(m["body"], bp), add_special_tokens=False) for m in data[a]["history"]]
        n_own = sum(map(len, own))
        seen = {" ".join(m["body"].split()) for m in data[a]["history"] + data[a]["test"]}
        cs = before[before["from"].isin(corr)].sort_values("date", ascending=False)
        socio, n_socio = mail_docs(cs["body"], tok, n_own, set(seen))
        others = before[~before["from"].isin(corr | {addr})].sample(frac=1.0, random_state=0)
        rnd, n_rnd = mail_docs(others["body"], tok, n_socio, set(seen))
        other = E.AUTHORS[(E.AUTHORS.index(a) + 1) % len(E.AUTHORS)]
        obp = S.boilerplate(data[other]["history"])
        oth = [tok.encode(S.strip(m["body"], obp), add_special_tokens=False)
               for m in data[other]["history"][-1000:]]
        socio_info[a] = {"correspondents": len(corr), "socio_emails": len(socio), "socio_tokens": n_socio,
                         "own_tokens": n_own, "random_tokens": n_rnd}
        print(f"{a:16s} {len(corr):3d} correspondents; own {n_own} tokens, socio {len(socio)} emails "
              f"{n_socio} tokens, random {n_rnd}", flush=True)
        mems = {"own": E.Memory(own), "other": E.Memory(oth), "socio": E.Memory(socio),
                "own+socio": E.Memory(own + socio), "own+random": E.Memory(own + rnd)}
        for i in range(E.N_TEST):
            t = targets[(a, i)]
            target = tok.encode(S.strip(tok.decode(t["target"]), bp), add_special_tokens=False)
            prop = {d: [] for d in DRAFTERS}
            for j in range(len(target)):
                ctx = t["prompt"] + target[:j]
                p = pld.draft_ids(ctx, 1)
                prop["pld"].append(p[0] if p else None)
                for m, mem in mems.items():
                    q = p or mem.draft_ids(ctx, 1)
                    prop[f"pld+{m}"].append(q[0] if q else None)
            rows.append({"author": a, "i": i, "target": target, "proposals": prop})
        del mems
    SOCIO.write_text(json.dumps(socio_info, indent=1))
    with PROPOSALS.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def position_stats(model, torch, prompt, target, props):
    """Per target position: top-3 ids, log-probs of the real token and of
    every proposed token, entropy."""
    with torch.no_grad():
        x = torch.tensor([prompt + target], device="mps")
        lg = model(input_ids=x).logits[0, len(prompt) - 1:-1].float()
    lp = torch.log_softmax(lg, -1)
    ent = -(lp.exp() * lp).sum(-1)
    top = lp.topk(3, -1)
    out = []
    for j, y in enumerate(target):
        cand = {x for x in (props[d][j] for d in DRAFTERS) if x is not None} | {y}
        out.append({"top3": top.indices[j].tolist(), "top_lp": float(top.values[j, 0]),
                    "ent": float(ent[j]), "lp": {str(x): float(lp[j, x]) for x in cand}})
    return out


def score():
    import torch
    from peft import PeftModel

    rows = [json.loads(l) for l in PROPOSALS.open()]
    style_prompt = {(t["author"], t["i"]): t["prompt"] for t in map(json.loads, E.TARGETS.open())
                    if t["kind"] == "style"}
    real_prompt = {(t["author"], t["i"]): t["prompt"] for t in map(json.loads, E.TARGETS.open())
                   if t["kind"] == "real"}
    done = set()
    if SCORES.exists():
        done = {(r["author"], r["i"], r["verifier"]) for r in map(json.loads, SCORES.open())}
    ver = L.Verifier()
    base = ver.model

    def run(model, v, a):
        for r in rows:
            if r["author"] != a or (a, r["i"], v) in done or not r["target"]:
                continue
            prompt = style_prompt[(a, r["i"])] if v == "style" else real_prompt[(a, r["i"])]
            stats = position_stats(model, torch, prompt, r["target"], r["proposals"])
            ver.release()
            with SCORES.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"author": a, "i": r["i"], "verifier": v, "stats": stats}) + "\n")
        print(f"  {a} {v} done", flush=True)

    for a in E.AUTHORS:
        run(base, "base", a)
        run(base, "style", a)
        for v, d in (("lora", "enron_lora"), ("lora60", "enron_lora60")):
            if all((a, r["i"], v) in done for r in rows if r["author"] == a):
                continue
            model = PeftModel.from_pretrained(base, str(L.STUDY / d / a))
            model.eval()
            run(model, v, a)
            base = model.unload()
            ver.release()


def choose(st, x, rule):
    """The combined system's token: the proposal x if the rule accepts it, else top-1."""
    top1 = st["top3"][0]
    if x is None or x == top1:
        return top1
    lpx = st["lp"][str(x)]
    if rule == "exact":
        return top1
    if rule.startswith("ratio>="):
        return x if lpx - st["top_lp"] >= math.log(float(rule[7:])) else top1
    if rule == "typical":
        return x if math.exp(lpx) > min(0.09, 0.3 * math.exp(-st["ent"])) else top1
    raise ValueError(rule)


def summary():
    props = {(r["author"], r["i"]): r for r in map(json.loads, PROPOSALS.open())}
    scores = [json.loads(l) for l in SCORES.open()] if SCORES.exists() else []
    info = json.loads(SOCIO.read_text())
    print("Next-token accuracy (%) on the authors' real continuations, signatures stripped; "
          "teacher-forced, pooled over positions")
    print("\nSociolects: " + "; ".join(f"{a.split('.')[1]} {v['correspondents']} corr., "
                                       f"{v['socio_tokens'] // 1000}k tok (own {v['own_tokens'] // 1000}k)"
                                       for a, v in info.items()))
    for sel_name, keep in [("all authors", lambda a: True),
                           ("without Shackleton", lambda a: a != "sara.shackleton")]:
        rs = [r for k, r in props.items() if keep(k[0])]
        n = sum(len(r["target"]) for r in rs)
        print(f"\n== {sel_name}: {n} positions ==\nDrafter alone (hit rate; coverage = share of positions "
              f"with a proposal)")
        for d in DRAFTERS:
            hit = sum(p == y for r in rs for p, y in zip(r["proposals"][d], r["target"]))
            cov = sum(p is not None for r in rs for p in r["proposals"][d])
            print(f"  {d:16s} hit {100 * hit / n:5.1f}  coverage {100 * cov / n:5.1f}  "
                  f"precision {100 * hit / max(cov, 1):5.1f}")
        print(f"\nVerifier alone and combined (rank-1 accuracy; top3 and mean log-prob for the verifier)")
        print(f"  {'verifier':8s} {'top1':>5s} {'top3':>5s} {'lp':>6s}   " + " ".join(
            f"{d[4:] + ':' + r.replace('ratio>=', 'r'):>16s}" for d in ("pld+own", "pld+other", "pld+socio")
            for r in RULES))
        for v in VERIFIERS:
            ss = [s for s in scores if s["verifier"] == v and keep(s["author"])]
            if not ss:
                continue
            m = t1 = t3 = 0
            lp = 0.0
            comb = Counter()
            for s in ss:
                r = props[(s["author"], s["i"])]
                for j, (st, y) in enumerate(zip(s["stats"], r["target"])):
                    m += 1
                    t1 += st["top3"][0] == y
                    t3 += y in st["top3"]
                    lp += st["lp"][str(y)]
                    for d in DRAFTERS:
                        for rule in RULES:
                            comb[(d, rule)] += choose(st, r["proposals"][d][j], rule) == y
            print(f"  {v:8s} {100 * t1 / m:5.1f} {100 * t3 / m:5.1f} {lp / m:6.2f}   " + " ".join(
                f"{100 * comb[(d, ru)] / m:16.1f}" for d in ("pld+own", "pld+other", "pld+socio")
                for ru in RULES))
            print(f"  {'':8s} {'':5s} {'':5s} {'':6s}   " + " ".join(
                f"{d[4:] + ':' + ru.replace('ratio>=', 'r'):>16s}" for d in ("pld+own+socio", "pld+own+random")
                for ru in RULES))
            print(f"  {'':8s} {'':5s} {'':5s} {'':6s}   " + " ".join(
                f"{100 * comb[(d, ru)] / m:16.1f}" for d in ("pld+own+socio", "pld+own+random")
                for ru in RULES))


if __name__ == "__main__":
    {"prepare": prepare, "score": score, "summary": summary}[sys.argv[1]]()
