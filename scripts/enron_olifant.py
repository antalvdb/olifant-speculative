"""Olifant memories for paper C: the idiolect and sociolect memories of
enron_nexttoken.py and enron_division.py, but as Olifant (TiMBL IGTree, four
tokens of left context) instead of the token n-gram memory, as in the
Soothsayer system of Stoop and van den Bosch (2014), plus a general Olifant
model trained on web text as the back-off.

Every memory is trained on exactly the same Qwen token ids as its n-gram
counterpart (same mail, same random controls). Each test position is
classified with the four preceding tokens of opening and target; we keep the
predicted token and the matching depth (number of context tokens matched in
the tree; 0 = nothing matched, the tree's default).

    python scripts/enron_olifant.py general     # train the general Olifant (once)
    python scripts/enron_olifant.py prepare     # train and test all memories
    python scripts/enron_olifant.py summary     # memories alone, chains, bootstrap
    python scripts/enron_olifant.py score       # verifier passes (GPU)
    python scripts/enron_olifant.py combined    # with the language models

Output: results/edge_study/enron_olifant.jsonl (per email and memory:
prediction and depth per position), enron_olifant_scores.jsonl.
"""
from __future__ import annotations

import json
import math
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import enron_division as D  # noqa: E402
import enron_nexttoken as N  # noqa: E402
import enron_personal_pilot as E  # noqa: E402
import enron_signatures as S  # noqa: E402
import lenient_live as L  # noqa: E402

OUT = L.STUDY / "enron_olifant.jsonl"
NARROW = L.STUDY / "enron_olifant_narrow.jsonl"
SCORES = L.STUDY / "enron_olifant_scores.jsonl"
SCORES_X = L.STUDY / "enron_olifant_scores_extra.jsonl"
WORK = L.STUDY / "enron_olifant"
GENERAL_TEXT = Path.home() / "Experiments/WOPR/edufineweb/edufineweb_val_000000.txt"
GENERAL_TOKENS = 55_000_000  # the size of the general corpus of Stoop and van den Bosch (2014), in tokens
GENERAL = WORK / "general.l4r0.igtree.ibase"
WIN = 4
SEEDS = [0, 1, 2, 3, 4]
UNITS = ["socio", "corec", "comm"]
MEMS = ["own", "other"] + [m for u in UNITS for m in
                           [u, f"own+{u}"] + [f"own+rnd-{u}-s{s}" for s in SEEDS]]
NARROW_SIZES = ["20", "10"]  # closest correspondents only, as socio20/socio10 in enron_nexttoken
NARROW_MEMS = [m for n in NARROW_SIZES for m in
               [f"socio{n}", f"own+socio{n}"] + [f"own+rnd-socio{n}-s{s}" for s in SEEDS]]


def windows(ids, pad=True):
    """l4r0 instances of one document: four tokens of left context, then the token."""
    ctx = ["_"] * WIN if pad else []
    for x in ids:
        yield ",".join(ctx[-WIN:] + [str(x)])
        ctx.append(str(x))


def write_train(docs, path):
    with path.open("w") as f:
        for d in docs:
            for line in windows(d):
                f.write(line + "\n")


def classify(train, test, out, ibase=None):
    """Train (or load) an IGTree and classify the test file; returns
    [(prediction, depth)] in test order."""
    src = ["-i", str(ibase)] if ibase else ["-f", str(train)]
    log = out.with_suffix(".log")
    with log.open("w") as lf:
        # timbl's exit status is not reliable (1 after a successful run), so check the output
        subprocess.run(["timbl", "-a1", *src, "-t", str(test), "-o", str(out), "+v", "md", "-F", "C4.5"],
                       stdout=lf, stderr=subprocess.STDOUT)
    res = []
    for line in out.open():  # FileNotFoundError if timbl failed
        inst, md = line.rstrip("\n").rsplit(" ", 1)
        res.append((int(inst.rsplit(",", 1)[1]), int(md.split(":")[0])))
    return res


def test_positions(a, rows, targets):
    """Instances for every target position of the author's 20 test emails:
    the four tokens before it in opening + target (teacher forcing)."""
    lines, index = [], []
    for i in range(E.N_TEST):
        r, prompt = rows[(a, i)], targets[(a, i)]["prompt"]
        ctx = prompt + r["target"]
        for j, y in enumerate(r["target"]):
            c = ([("_")] * WIN + [str(x) for x in ctx[:len(prompt) + j]])[-WIN:]
            lines.append(",".join(c + [str(y)]))
            index.append((i, j))
    return lines, index


def author_docs(a, df, data, tok):
    """The training mail of every memory of author a, as in enron_nexttoken and
    enron_division (same units, same size caps, same random seeds)."""
    import pandas as pd

    addr = f"{a}@enron.com"
    cutoff = pd.Timestamp(data[a]["test"][0]["date"])
    before = df[df["date"] < cutoff]
    sent = Counter(x for to in before[before["from"] == addr]["to"] for x in to)
    recv = Counter(before[before["to"].apply(lambda to: addr in to)]["from"])
    corr = {x for x in sent if x != addr and sent[x] >= N.MIN_MAIL and recv[x] >= N.MIN_MAIL}
    bp = S.boilerplate(data[a]["history"])
    own = [tok.encode(S.strip(m["body"], bp), add_special_tokens=False) for m in data[a]["history"]]
    n_own = sum(map(len, own))
    seen = {" ".join(m["body"].split()) for m in data[a]["history"] + data[a]["test"]}
    other = E.AUTHORS[(E.AUTHORS.index(a) + 1) % len(E.AUTHORS)]
    obp = S.boilerplate(data[other]["history"])
    docs = {"own": own, "other": [tok.encode(S.strip(m["body"], obp), add_special_tokens=False)
                                  for m in data[other]["history"][-1000:]]}
    units = {"socio": corr, "corec": D.corec_circle(before, addr), "comm": D.community(before, addr)}
    for u, members in units.items():
        ms = before[before["from"].isin(members)].sort_values("date", ascending=False)
        unit, n_unit = N.mail_docs(ms["body"], tok, n_own, set(seen))
        docs[u], docs[f"own+{u}"] = unit, own + unit
        for s in SEEDS:
            others = before[~before["from"].isin(members | {addr})].sample(frac=1.0, random_state=s)
            rnd, _ = N.mail_docs(others["body"], tok, n_unit, set(seen))
            docs[f"own+rnd-{u}-s{s}"] = own + rnd
        print(f"{a:16s} {u:5s}: {len(members)} members, {n_unit} tokens (own {n_own})", flush=True)
    return docs


def general():
    """A general Olifant: IGTree on the first GENERAL_TOKENS Qwen tokens of
    FineWeb-Edu text, one paragraph per line."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(L.MODEL)
    WORK.mkdir(parents=True, exist_ok=True)
    train = WORK / "general.l4r0"
    n = 0
    with train.open("w") as f, GENERAL_TEXT.open() as src:
        for line in src:
            line = line.replace("<|endoftext|>", "").strip()  # one paragraph per line
            if not line:
                continue
            ids = tok.encode(line, add_special_tokens=False)
            for inst in windows(ids):
                f.write(inst + "\n")
            n += len(ids)
            if n >= GENERAL_TOKENS:
                break
    print(f"general: {n} tokens -> {train}", flush=True)
    with (WORK / "general.train.log").open("w") as lf:
        subprocess.run(["timbl", "-a1", "-f", str(train), "-I", str(GENERAL), "-F", "C4.5"],
                       stdout=lf, stderr=subprocess.STDOUT, check=True)
    train.unlink()
    print(f"general ibase -> {GENERAL}", flush=True)


def prepare():
    import pandas as pd
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(L.MODEL)
    data = {r["author"]: r for r in map(json.loads, E.EMAILS.open())}
    rows = {(r["author"], r["i"]): r for r in map(json.loads, N.PROPOSALS.open())}
    targets = {(t["author"], t["i"]): t for t in map(json.loads, E.TARGETS.open()) if t["kind"] == "real"}
    df = D.corpus()
    WORK.mkdir(parents=True, exist_ok=True)
    out = []
    for a in E.AUTHORS:
        docs = author_docs(a, df, data, tok)
        lines, index = test_positions(a, rows, targets)
        test = WORK / f"{a}.test"
        test.write_text("\n".join(lines) + "\n")
        res = {}
        for m in ["general"] + MEMS:
            train = WORK / f"{a}.{m}.train"
            if m != "general":
                write_train(docs[m], train)
            res[m] = classify(train, test, WORK / f"{a}.{m}.out", GENERAL if m == "general" else None)
            if m != "general":
                train.unlink()
            hit = sum(p == int(l.rsplit(",", 1)[1]) for (p, _), l in zip(res[m], lines))
            print(f"  {a:16s} {m:22s} hit {100 * hit / len(lines):5.1f}", flush=True)
        for i in range(E.N_TEST):
            js = [k for k, (ii, _) in enumerate(index) if ii == i]
            out.append({"author": a, "i": i, "olifant": {m: [list(res[m][k]) for k in js] for m in res}})
    with OUT.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")


def narrow_docs(a, df, data, tok):
    """socio20/socio10 of enron_nexttoken (the 20 or 10 correspondents with the
    most mail both ways, newest mail first, capped at the size of own), with
    five random controls each from senders outside all correspondents."""
    import pandas as pd

    addr = f"{a}@enron.com"
    cutoff = pd.Timestamp(data[a]["test"][0]["date"])
    before = df[df["date"] < cutoff]
    sent = Counter(x for to in before[before["from"] == addr]["to"] for x in to)
    recv = Counter(before[before["to"].apply(lambda to: addr in to)]["from"])
    ranked = sorted((x for x in sent if x != addr and sent[x] >= N.MIN_MAIL and recv[x] >= N.MIN_MAIL),
                    key=lambda x: -min(sent[x], recv[x]))
    bp = S.boilerplate(data[a]["history"])
    own = [tok.encode(S.strip(m["body"], bp), add_special_tokens=False) for m in data[a]["history"]]
    n_own = sum(map(len, own))
    seen = {" ".join(m["body"].split()) for m in data[a]["history"] + data[a]["test"]}
    docs = {}
    for n in NARROW_SIZES:
        cs = before[before["from"].isin(set(ranked[:int(n)]))].sort_values("date", ascending=False)
        unit, n_unit = N.mail_docs(cs["body"], tok, n_own, set(seen))
        docs[f"socio{n}"], docs[f"own+socio{n}"] = unit, own + unit
        for s in SEEDS:
            others = before[~before["from"].isin(set(ranked) | {addr})].sample(frac=1.0, random_state=s)
            rnd, _ = N.mail_docs(others["body"], tok, n_unit, set(seen))
            docs[f"own+rnd-socio{n}-s{s}"] = own + rnd
        print(f"{a:16s} socio{n}: {n_unit} tokens (own {n_own})", flush=True)
    return docs


def narrow():
    """Olifant versions of the socio20/socio10 memories (results in NARROW)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(L.MODEL)
    data = {r["author"]: r for r in map(json.loads, E.EMAILS.open())}
    rows = {(r["author"], r["i"]): r for r in map(json.loads, N.PROPOSALS.open())}
    targets = {(t["author"], t["i"]): t for t in map(json.loads, E.TARGETS.open()) if t["kind"] == "real"}
    df = D.corpus()
    out = []
    for a in E.AUTHORS:
        docs = narrow_docs(a, df, data, tok)
        lines, index = test_positions(a, rows, targets)
        test = WORK / f"{a}.test"
        test.write_text("\n".join(lines) + "\n")
        res = {}
        for m in NARROW_MEMS:
            train = WORK / f"{a}.{m}.train"
            write_train(docs[m], train)
            res[m] = classify(train, test, WORK / f"{a}.{m}.out")
            train.unlink()
            hit = sum(p == int(l.rsplit(",", 1)[1]) for (p, _), l in zip(res[m], lines))
            print(f"  {a:16s} {m:22s} hit {100 * hit / len(lines):5.1f}", flush=True)
        for i in range(E.N_TEST):
            js = [k for k, (ii, _) in enumerate(index) if ii == i]
            out.append({"author": a, "i": i, "olifant": {m: [list(res[m][k]) for k in js] for m in res}})
    with NARROW.open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")


def proposals(min_depth=1):
    """Drafters as in enron_nexttoken: prompt lookup first, then the memory.
    oli:X is Olifant memory X when it matches at least min_depth context
    tokens; oli:X>gen backs off to the general Olifant (as Soothsayer), and
    gen is the general Olifant alone."""
    base = {(r["author"], r["i"]): r for r in map(json.loads, N.PROPOSALS.open())}
    narrow = {}
    if NARROW.exists():
        narrow = {(r["author"], r["i"]): r["olifant"] for r in map(json.loads, NARROW.open())}
    mems = MEMS + (NARROW_MEMS if narrow else [])
    for r in map(json.loads, OUT.open()):
        b = base[(r["author"], r["i"])]
        pl, o = b["proposals"]["pld"], {**r["olifant"], **narrow.get((r["author"], r["i"]), {})}
        b["olifant"] = o
        gen = [p for p, _ in o["general"]]
        b["proposals"]["pld+gen"] = [pl[j] if pl[j] is not None else gen[j] for j in range(len(pl))]
        for m in mems:
            mine = [p if d >= min_depth else None for p, d in o[m]]
            b["proposals"][f"pld+oli:{m}"] = [pl[j] if pl[j] is not None else mine[j] for j in range(len(pl))]
            b["proposals"][f"pld+oli:{m}>gen"] = [pl[j] if pl[j] is not None else
                                                  mine[j] if mine[j] is not None else gen[j]
                                                  for j in range(len(pl))]
    return base


def ctl(hits, name, unit):
    """Mean hit vector over the five random controls of a unit."""
    import numpy as np

    return np.mean([hits[name.replace(f"own+{unit}", f"own+rnd-{unit}-s{s}")] for s in SEEDS], axis=0)


def boot(a, b, keys, nn, n_boot=10000):
    import numpy as np

    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    d = 100 * (a.sum() - b.sum()) / nn.sum()
    bs = 100 * ((a - b)[idx].sum(1)) / nn[idx].sum(1)
    p = min(1.0, 2 * min((bs <= 0).mean(), (bs >= 0).mean()))
    return d, np.percentile(bs, 2.5), np.percentile(bs, 97.5), p


def summary(n_boot=10000):
    import numpy as np
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(L.MODEL)
    clen = {}

    def chars(x):
        if x not in clen:
            clen[x] = len(tok.decode([x]))
        return clen[x]

    base = proposals()
    keys = sorted(base)
    nn = np.array([len(base[k]["target"]) for k in keys], dtype=float)
    total_chars = sum(chars(y) for k in keys for y in base[k]["target"])
    names = list(base[keys[0]]["proposals"])
    hits, saved, cov = {}, {}, {}
    for d in names:
        h = [[p == y for p, y in zip(base[k]["proposals"][d], base[k]["target"])] for k in keys]
        hits[d] = np.array([sum(x) for x in h], dtype=float)
        saved[d] = sum(chars(y) - 1 for k, hk in zip(keys, h) for ok, y in zip(hk, base[k]["target"]) if ok)
        cov[d] = sum(p is not None for k in keys for p in base[k]["proposals"][d]) / nn.sum()
    depth = Counter(d for k in keys for _, d in base[k]["olifant"]["own"])
    print(f"{int(nn.sum())} positions. Olifant own-memory matching depth: " +
          ", ".join(f"{d}: {100 * c / nn.sum():.1f}%" for d, c in sorted(depth.items())))
    show = ["pld", "pld+gen", "pld+other", "pld+socio", "pld+own", "pld+own+random", "pld+own+socio"]
    show += [f"pld+oli:{m}{s}" for m in ["other", "socio", "corec", "comm", "own", "own+socio",
                                         "own+corec", "own+comm"] for s in ("", ">gen")]
    print(f"\n{'drafter':28s} {'hit':>5s} {'cov':>5s} {'KS':>5s}  " +
          " ".join(f"{a.split('.')[1][:8]:>8s}" for a in E.AUTHORS))
    for d in show:
        per = [100 * hits[d][[k[0] == a for k in keys]].sum() / nn[[k[0] == a for k in keys]].sum()
               for a in E.AUTHORS]
        print(f"{d:28s} {100 * hits[d].sum() / nn.sum():5.1f} {100 * cov[d]:5.1f} "
              f"{100 * saved[d] / total_chars:5.1f}  " + " ".join(f"{x:8.1f}" for x in per))
    print("\nRandom controls (mean of 5 seeds), hit rate")
    for s in ("", ">gen"):
        for u in UNITS:
            c = np.mean([hits[f"pld+oli:own+rnd-{u}-s{x}{s}"] for x in SEEDS], axis=0)
            sd = np.std([100 * hits[f"pld+oli:own+rnd-{u}-s{x}{s}"].sum() / nn.sum() for x in SEEDS])
            ks = np.mean([100 * saved[f"pld+oli:own+rnd-{u}-s{x}{s}"] / total_chars for x in SEEDS])
            print(f"  pld+oli:own+rnd-{u}{s:4s}  {100 * c.sum() / nn.sum():5.2f} (sd {sd:.2f})  KS {ks:5.2f}")
    print(f"\nPaired bootstrap over {len(keys)} emails ({n_boot} resamples): A - B in hit-rate points, "
          "95% interval, p, authors with A > B")

    def comp(an, a_, bn, b_):
        d, lo, hi, p = boot(a_, b_, keys, nn, n_boot)
        wins = sum(a_[[k[0] == au for k in keys]].sum() / nn[[k[0] == au for k in keys]].sum() >
                   b_[[k[0] == au for k in keys]].sum() / nn[[k[0] == au for k in keys]].sum() for au in E.AUTHORS)
        print(f"  {an:30s} - {bn:30s} {d:+6.2f}  [{lo:+6.2f}, {hi:+6.2f}]  p={p:.4f}  {wins}/6")

    for s in ("", ">gen"):
        comp(f"pld+oli:own{s}", hits[f"pld+oli:own{s}"], f"pld+oli:other{s}", hits[f"pld+oli:other{s}"])
        comp(f"pld+oli:own{s}", hits[f"pld+oli:own{s}"], "pld+gen", hits["pld+gen"])
        for u in UNITS:
            comp(f"pld+oli:own+{u}{s}", hits[f"pld+oli:own+{u}{s}"], f"controls{s}",
                 np.mean([hits[f"pld+oli:own+rnd-{u}-s{x}{s}"] for x in SEEDS], axis=0))
    comp("pld+oli:own", hits["pld+oli:own"], "pld+own (n-gram)", hits["pld+own"])
    comp("pld+oli:own+socio", hits["pld+oli:own+socio"], "pld+own+socio (n-gram)", hits["pld+own+socio"])
    for s in ("", ">gen"):
        comp(f"pld+oli:own{s}", hits[f"pld+oli:own{s}"], f"pld+oli:socio{s}", hits[f"pld+oli:socio{s}"])
        comp(f"pld+oli:socio{s}", hits[f"pld+oli:socio{s}"], f"pld+oli:other{s}", hits[f"pld+oli:other{s}"])
        comp(f"pld+oli:own+comm{s}", hits[f"pld+oli:own+comm{s}"], f"pld+oli:own+socio{s}",
             hits[f"pld+oli:own+socio{s}"])
    if "pld+oli:socio10" not in hits:
        return
    print("\nClosest correspondents only (socio20, socio10)")
    for n in NARROW_SIZES:
        for s in ("", ">gen"):
            d = f"pld+oli:socio{n}{s}"
            c = np.mean([hits[f"pld+oli:own+rnd-socio{n}-s{x}{s}"] for x in SEEDS], axis=0)
            print(f"  {d:28s} {100 * hits[d].sum() / nn.sum():5.1f} cov {100 * cov[d]:5.1f}  "
                  f"own+socio{n}{s} {100 * hits[f'pld+oli:own+socio{n}{s}'].sum() / nn.sum():5.2f}  "
                  f"controls {100 * c.sum() / nn.sum():5.2f}")
    for n in NARROW_SIZES:
        for s in ("", ">gen"):
            comp(f"pld+oli:own+socio{n}{s}", hits[f"pld+oli:own+socio{n}{s}"], f"controls{n}{s}",
                 np.mean([hits[f"pld+oli:own+rnd-socio{n}-s{x}{s}"] for x in SEEDS], axis=0))
            comp(f"pld+oli:socio{n}{s}", hits[f"pld+oli:socio{n}{s}"], f"pld+oli:socio{s}",
                 hits[f"pld+oli:socio{s}"])


VERIFIERS = ["base", "style", "lora", "lora60"]
RULES = ["ratio>=0.5", "ratio>=0.2", "typical"]
COMBINED = ["pld+gen", "pld+oli:own", "pld+oli:own>gen", "pld+oli:own+socio>gen", "pld+oli:own+comm>gen"]


def score(keep=None, out=SCORES, verifiers=VERIFIERS):
    """One teacher-forced pass per verifier and email, storing the log-prob of
    every Olifant proposal (as enron_division.score)."""
    import torch
    from peft import PeftModel

    props = proposals()
    keep = keep or COMBINED + [f"pld+oli:own+rnd-{u}-s{s}>gen" for u in ("socio", "comm") for s in SEEDS]
    style_prompt = {(t["author"], t["i"]): t["prompt"] for t in map(json.loads, E.TARGETS.open())
                    if t["kind"] == "style"}
    real_prompt = {(t["author"], t["i"]): t["prompt"] for t in map(json.loads, E.TARGETS.open())
                   if t["kind"] == "real"}
    done = set()
    if out.exists():
        done = {(r["author"], r["i"], r["verifier"]) for r in map(json.loads, out.open())}
    ver = L.Verifier()
    base = ver.model

    def stats(model, prompt, r):
        target = r["target"]
        with torch.no_grad():
            x = torch.tensor([prompt + target], device="mps")
            lg = model(input_ids=x).logits[0, len(prompt) - 1:-1].float()
        lp = torch.log_softmax(lg, -1)
        ent = -(lp.exp() * lp).sum(-1)
        top = lp.topk(3, -1)
        out = []
        for j, y in enumerate(target):
            cand = {r["proposals"][d][j] for d in keep if r["proposals"][d][j] is not None} | {y}
            out.append({"top3": top.indices[j].tolist(), "top_lp": float(top.values[j, 0]),
                        "ent": float(ent[j]), "lp": {str(c): float(lp[j, c]) for c in cand}})
        return out

    def run(model, v, a):
        for (au, i), r in sorted(props.items()):
            if au != a or (a, i, v) in done or not r["target"]:
                continue
            prompt = style_prompt[(a, i)] if v == "style" else real_prompt[(a, i)]
            st = stats(model, prompt, r)
            ver.release()
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"author": a, "i": i, "verifier": v, "stats": st}) + "\n")
        print(f"  {a} {v} done", flush=True)

    for a in E.AUTHORS:
        for v in ("base", "style"):
            if v in verifiers:
                run(base, v, a)
        for v, d in (("lora", "enron_lora"), ("lora60", "enron_lora60")):
            if v not in verifiers or all((a, i, v) in done for (au, i) in props if au == a):
                continue
            model = PeftModel.from_pretrained(base, str(L.STUDY / d / a))
            model.eval()
            run(model, v, a)
            base = model.unload()
            ver.release()


def combined(n_boot=10000):
    """Accuracy of each verifier alone and combined with the Olifant memories;
    sociolect against the mean of its five random controls."""
    import numpy as np

    props = proposals()
    st = defaultdict(dict)
    for r in map(json.loads, SCORES.open()):
        st[r["verifier"]][(r["author"], r["i"])] = r["stats"]
    if SCORES_X.exists():  # log-probs of further proposals (score_extra), same positions
        for r in map(json.loads, SCORES_X.open()):
            for x, y in zip(st[r["verifier"]][(r["author"], r["i"])], r["stats"]):
                x["lp"].update(y["lp"])
    extra = ["pld+oli:other>gen"] if SCORES_X.exists() else []
    keys = sorted(k for k in props if props[k]["target"])
    nn = np.array([len(props[k]["target"]) for k in keys], dtype=float)

    def hits(v, d, rule):
        out = []
        for k in keys:
            y, s = props[k]["target"], st[v][k]
            if d is None:
                out.append(sum(s[j]["top3"][0] == y[j] for j in range(len(y))))
            else:
                p = props[k]["proposals"][d]
                out.append(sum(N.choose(s[j], p[j], rule) == y[j] for j in range(len(y))))
        return np.array(out, dtype=float)

    def wins(a_, b_):
        return sum(a_[[k[0] == au for k in keys]].sum() > b_[[k[0] == au for k in keys]].sum()
                   for au in E.AUTHORS)

    for v in VERIFIERS:
        if len(st[v]) < len(keys):
            continue
        alone = hits(v, None, None)
        print(f"\n{v}: alone {100 * alone.sum() / nn.sum():.2f}")
        for rule in RULES:
            h = {d: hits(v, d, rule) for d in COMBINED + (extra if v == "base" else [])}
            for u in ("socio", "comm"):
                h[f"ctl:{u}"] = np.mean([hits(v, f"pld+oli:own+rnd-{u}-s{s}>gen", rule) for s in SEEDS], axis=0)
            print(f"  {rule:11s} " + "  ".join(f"{d.replace('pld+', '')} {100 * x.sum() / nn.sum():.2f}"
                                                for d, x in h.items()))
            for a_, b_ in (("pld+oli:own>gen", None), ("pld+oli:own>gen", "pld+gen"),
                           ("pld+oli:own+socio>gen", "ctl:socio"), ("pld+oli:own+comm>gen", "ctl:comm")):
                bb = alone if b_ is None else h[b_]
                d, lo, hi, p = boot(h[a_], bb, keys, nn, n_boot)
                print(f"    {a_:24s} - {b_ or 'alone':16s} {d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}] p={p:.4f}"
                      f"  {wins(h[a_], bb)}/6")
            if "pld+oli:other>gen" in h:
                for a_, b_ in (("pld+oli:other>gen", None), ("pld+oli:own>gen", "pld+oli:other>gen")):
                    bb = alone if b_ is None else h[b_]
                    d, lo, hi, p = boot(h[a_], bb, keys, nn, n_boot)
                    print(f"    {a_:24s} - {b_ or 'alone':16s} {d:+6.2f} [{lo:+6.2f}, {hi:+6.2f}] p={p:.4f}"
                          f"  {wins(h[a_], bb)}/6")


def score_extra():
    """Log-probs of the colleague's Olifant memory under the plain model, for the
    'is the combination gain personal' control (SCORES_X; merged in combined)."""
    score(keep=["pld+oli:other>gen"], out=SCORES_X, verifiers=["base"])


def keystrokes():
    """Keystrokes saved (%) per author, as enron_nexttoken.keystrokes, with the
    Olifant memories (with back-off to the general Olifant)."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(L.MODEL)
    clen = {}

    def chars(x):
        if x not in clen:
            clen[x] = len(tok.decode([x]))
        return clen[x]

    props = proposals()
    st = defaultdict(dict)
    for r in map(json.loads, SCORES.open()):
        st[r["verifier"]][(r["author"], r["i"])] = r["stats"]
    keys = sorted(k for k in props if props[k]["target"])
    systems = [("prompt lookup", "pld", None, None), ("general", "pld+gen", None, None),
               ("+ other memory", "pld+oli:other>gen", None, None),
               ("+ socio memory", "pld+oli:socio>gen", None, None),
               ("+ own memory", "pld+oli:own>gen", None, None)]
    systems += [(v, None, v, None) for v in VERIFIERS]
    systems += [(f"{v} + own a=0.5", "pld+oli:own>gen", v, "ratio>=0.5") for v in VERIFIERS]
    print("Keystrokes saved (%), one next-token suggestion per position, one keystroke to accept; "
          "accuracy (%) in brackets")
    print(f"  {'system':22s} {'all':>12s}" + "".join(f"{a.split('.')[1][:10]:>13s}" for a in E.AUTHORS))
    for name, d, v, rule in systems:
        tot = defaultdict(lambda: [0, 0, 0, 0])  # saved, chars, hits, positions
        for k in keys:
            y = props[k]["target"]
            for j, yy in enumerate(y):
                if v is None:
                    p = props[k]["proposals"][d][j]
                elif d is None:
                    p = st[v][k][j]["top3"][0]
                else:
                    p = N.choose(st[v][k][j], props[k]["proposals"][d][j], rule)
                for g in (k[0], "all"):
                    t = tot[g]
                    t[0] += chars(yy) - 1 if p == yy else 0
                    t[1] += chars(yy)
                    t[2] += p == yy
                    t[3] += 1
        print(f"  {name:22s}" + "".join(f"{100 * tot[g][0] / tot[g][1]:6.1f} ({100 * tot[g][2] / tot[g][3]:4.1f})"
                                        for g in ["all"] + E.AUTHORS))


if __name__ == "__main__":
    {"general": general, "prepare": prepare, "narrow": narrow, "summary": summary, "score": score,
     "score_extra": score_extra, "combined": combined, "keystrokes": keystrokes}[sys.argv[1]]()
