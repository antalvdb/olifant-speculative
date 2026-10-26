"""Division sociolects for paper C: is the group language of a person's
organisational unit a better sociolect than the language of their frequent
correspondents (enron_nexttoken.py)?

The Enron data has no department field, so the unit is inferred from mail sent
before the author's test period, in two ways:

  corec   co-recipient circle: people addressed (to or cc) together with the
          author on mail the author did not send and with at most MAX_RCPT
          recipients, at least MIN_COREC times (peers copied on the same
          threads, small team lists; not company-wide mailings)
  comm    the author's community in the email graph: enron.com addresses,
          an edge where two people wrote to each other in both directions,
          weighted by message count; Louvain communities (seed 0)

For each, a memory of the unit's mail (newest first, capped at the size of the
author's own history, as the sociolect), and the same with the author's own
history added, against a control of the author's history plus the same number
of tokens from random senders outside the unit. Memories are scored on their
own (behind prompt lookup) on the same positions as enron_nexttoken.py: hit
rate, coverage, keystrokes saved, and the paired bootstrap over emails.

    python scripts/enron_division.py prepare
    python scripts/enron_division.py summary
    python scripts/enron_division.py controls   # random controls with seeds 1-4

Output: results/edge_study/enron_division.jsonl (proposals),
enron_division_info.json (unit sizes and overlap with correspondents).
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import enron_nexttoken as N  # noqa: E402
import enron_personal_pilot as E  # noqa: E402
import enron_signatures as S  # noqa: E402
import lenient_live as L  # noqa: E402

OUT = L.STUDY / "enron_division.jsonl"
INFO = L.STUDY / "enron_division_info.json"
MIN_COREC = 3
MAX_RCPT = 10  # co-recipiency only on small-group mail, not company-wide lists
UNITS = ["corec", "comm"]
MEMS = [f"{m}{u}" for u in UNITS for m in ("", "own+", "own+rnd-")]


def corpus():
    import glob

    import pandas as pd

    fs = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/datasets--corbt--enron-emails"
                              "/snapshots/*/data/*.parquet")))
    df = pd.concat([pd.read_parquet(f, columns=["from", "to", "cc", "date", "body"]) for f in fs])
    df["date"] = pd.to_datetime(df["date"], utc=True)
    df["rcpt"] = [set(t) | set(c if c is not None else []) for t, c in zip(df["to"], df["cc"])]
    return df


def enron(x):
    return isinstance(x, str) and x.endswith("@enron.com")


def corec_circle(before, addr):
    c = Counter()
    for frm, rc in zip(before["from"], before["rcpt"]):
        if frm != addr and addr in rc and len(rc) <= MAX_RCPT:
            c.update(x for x in rc if x != addr and enron(x))
    return {x for x, n in c.items() if n >= MIN_COREC}


def community(before, addr):
    import networkx as nx
    from networkx.algorithms.community import louvain_communities

    w = Counter()
    for frm, rc in zip(before["from"], before["rcpt"]):
        if enron(frm):
            for x in rc:
                if enron(x) and x != frm:
                    w[(frm, x)] += 1
    g = nx.Graph()
    for (a, b), n in sorted(w.items()):  # sorted: same graph, same communities every run
        if a < b and (b, a) in w:
            g.add_edge(a, b, weight=n + w[(b, a)])
    if addr not in g:
        return set()
    for c in louvain_communities(g, weight="weight", seed=0):
        if addr in c:
            return set(c) - {addr}
    return set()


def prepare():
    import pandas as pd
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(L.MODEL)
    data = {r["author"]: r for r in map(json.loads, E.EMAILS.open())}
    base = {(r["author"], r["i"]): r for r in map(json.loads, N.PROPOSALS.open())}
    targets = {(t["author"], t["i"]): t for t in map(json.loads, E.TARGETS.open()) if t["kind"] == "real"}
    df = corpus()
    info, rows = {}, []
    for a in E.AUTHORS:
        addr = f"{a}@enron.com"
        cutoff = pd.Timestamp(data[a]["test"][0]["date"])
        before = df[df["date"] < cutoff]
        sent = Counter(x for rc in before[before["from"] == addr]["rcpt"] for x in rc)
        recv = Counter(before[before["rcpt"].apply(lambda rc: addr in rc)]["from"])
        corr = {x for x in sent if x != addr and sent[x] >= N.MIN_MAIL and recv[x] >= N.MIN_MAIL}
        units = {"corec": corec_circle(before, addr), "comm": community(before, addr)}
        bp = S.boilerplate(data[a]["history"])
        own = [tok.encode(S.strip(m["body"], bp), add_special_tokens=False) for m in data[a]["history"]]
        n_own = sum(map(len, own))
        seen = {" ".join(m["body"].split()) for m in data[a]["history"] + data[a]["test"]}
        docs, info[a] = {}, {"own_tokens": n_own, "correspondents": len(corr)}
        for u, members in units.items():
            ms = before[before["from"].isin(members)].sort_values("date", ascending=False)
            unit, n_unit = N.mail_docs(ms["body"], tok, n_own, set(seen))
            others = before[~before["from"].isin(members | {addr})].sample(frac=1.0, random_state=0)
            rnd, n_rnd = N.mail_docs(others["body"], tok, n_unit, set(seen))
            docs[u], docs[f"own+{u}"], docs[f"own+rnd-{u}"] = unit, own + unit, own + rnd
            senders = set(ms["from"])
            info[a][u] = {"members": len(members), "members_who_wrote": len(senders & members),
                          "overlap_with_correspondents": len(members & corr),
                          "emails": len(unit), "tokens": n_unit, "random_tokens": n_rnd}
            print(f"{a:16s} {u:5s}: {len(members):4d} members, {len(members & corr):3d} also correspondents "
                  f"(of {len(corr)}), {len(unit)} emails, {n_unit} tokens (own {n_own}), random {n_rnd}",
                  flush=True)
        prop = {i: {} for i in range(E.N_TEST)}
        for m in MEMS:
            mem = E.Memory(docs[m])
            for i in range(E.N_TEST):
                r, prompt = base[(a, i)], targets[(a, i)]["prompt"]
                target, pl = r["target"], r["proposals"]["pld"]
                # As enron_nexttoken.prepare: prompt lookup first, the memory when it has nothing.
                prop[i][f"pld+{m}"] = [pl[j] if pl[j] is not None else
                                       (mem.draft_ids(prompt + target[:j], 1) or [None])[0]
                                       for j in range(len(target))]
            del mem
        for i in range(E.N_TEST):
            rows.append({"author": a, "i": i, "proposals": prop[i]})
    INFO.write_text(json.dumps(info, indent=1))
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


COMPARISONS = [
    ("pld+corec", "pld+socio"), ("pld+comm", "pld+socio"),
    ("pld+corec", "pld+other"), ("pld+comm", "pld+other"),
    ("pld+own", "pld+corec"), ("pld+own", "pld+comm"),
    ("pld+own+corec", "pld+own+rnd-corec"), ("pld+own+comm", "pld+own+rnd-comm"),
    ("pld+own+socio", "pld+own+random"),
]


def summary(n_boot=10000):
    import numpy as np
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(L.MODEL)
    clen = {}

    def chars(x):
        if x not in clen:
            clen[x] = len(tok.decode([x]))
        return clen[x]

    base = {(r["author"], r["i"]): r for r in map(json.loads, N.PROPOSALS.open())}
    for r in map(json.loads, OUT.open()):
        base[(r["author"], r["i"])]["proposals"].update(r["proposals"])
    info = json.loads(INFO.read_text())
    print("Division sociolects. Units per author: members (also correspondents / all correspondents), "
          "unit memory tokens (own tokens)")
    for a, v in info.items():
        print(f"  {a:16s} " + "  ".join(
            f"{u} {v[u]['members']} ({v[u]['overlap_with_correspondents']}/{v['correspondents']}), "
            f"{v[u]['tokens'] // 1000}k ({v['own_tokens'] // 1000}k)" for u in UNITS))
    drafters = ["pld", "pld+other", "pld+socio"] + [f"pld+{m}" for m in MEMS[:1] + MEMS[3:4]] + \
        ["pld+own", "pld+own+random", "pld+own+socio"] + [f"pld+{m}" for m in MEMS if m.startswith("own")]
    keys = sorted(base)
    n = sum(len(base[k]["target"]) for k in keys)
    total_chars = sum(chars(y) for k in keys for y in base[k]["target"])
    per = defaultdict(Counter)
    print(f"\n{n} positions; hit rate, coverage, keystrokes saved (%); per author hit rate")
    print(f"  {'drafter':22s} {'hit':>5s} {'cov':>5s} {'KS':>5s}  " + " ".join(f"{a.split('.')[1][:8]:>8s}"
                                                                         for a in E.AUTHORS))
    for d in drafters:
        hit = cov = sav = 0
        by_a = Counter()
        n_a = Counter()
        for k in keys:
            r = base[k]
            for p, y in zip(r["proposals"][d], r["target"]):
                cov += p is not None
                n_a[k[0]] += 1
                if p == y:
                    hit += 1
                    sav += max(chars(y) - 1, 0)
                    by_a[k[0]] += 1
                    per[k][d] += 1
        print(f"  {d:22s} {100 * hit / n:5.1f} {100 * cov / n:5.1f} {100 * sav / total_chars:5.1f}  "
              + " ".join(f"{100 * by_a[a] / n_a[a]:8.1f}" for a in E.AUTHORS))
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    nn = np.array([len(base[k]["target"]) for k in keys], dtype=float)
    print(f"\nPaired bootstrap over {len(keys)} emails ({n_boot} resamples): difference in hit-rate points, "
          f"95% interval, two-sided p, authors with A > B")
    for a, b in COMPARISONS:
        x = np.array([per[k][a] - per[k][b] for k in keys], dtype=float)
        obs = 100 * x.sum() / nn.sum()
        boot = 100 * x[idx].sum(1) / nn[idx].sum(1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
        wins = sum(sum(per[k][a] for k in keys if k[0] == au) > sum(per[k][b] for k in keys if k[0] == au)
                   for au in E.AUTHORS)
        print(f"  {a:22s} - {b:22s} {obs:+6.2f}  [{lo:+6.2f}, {hi:+6.2f}]  p={p:.4f}  {wins}/6")


CONTROLS = L.STUDY / "enron_division_controls.jsonl"
SEEDS = [1, 2, 3, 4]


def controls():
    """More random controls, to see how much the control itself varies: for the
    community and for the correspondents (as defined in enron_nexttoken), the
    author's history plus random senders outside the unit, size-matched to the
    unit's memory, with seeds 1-4 (seed 0 is the control in prepare and in
    enron_nexttoken)."""
    import pandas as pd
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(L.MODEL)
    data = {r["author"]: r for r in map(json.loads, E.EMAILS.open())}
    base = {(r["author"], r["i"]): r for r in map(json.loads, N.PROPOSALS.open())}
    targets = {(t["author"], t["i"]): t for t in map(json.loads, E.TARGETS.open()) if t["kind"] == "real"}
    info = json.loads(INFO.read_text())
    socio = json.loads(N.SOCIO.read_text())
    df = corpus()
    rows = []
    for a in E.AUTHORS:
        addr = f"{a}@enron.com"
        cutoff = pd.Timestamp(data[a]["test"][0]["date"])
        before = df[df["date"] < cutoff]
        # Correspondents exactly as enron_nexttoken.prepare (to field only).
        sent = Counter(x for to in before[before["from"] == addr]["to"] for x in to)
        recv = Counter(before[before["to"].apply(lambda to: addr in to)]["from"])
        corr = {x for x in sent if x != addr and sent[x] >= N.MIN_MAIL and recv[x] >= N.MIN_MAIL}
        units = {"comm": (community(before, addr), info[a]["comm"]["tokens"]),
                 "socio": (corr, socio[a]["socio"]["tokens"])}
        bp = S.boilerplate(data[a]["history"])
        own = [tok.encode(S.strip(m["body"], bp), add_special_tokens=False) for m in data[a]["history"]]
        seen = {" ".join(m["body"].split()) for m in data[a]["history"] + data[a]["test"]}
        prop = {i: {} for i in range(E.N_TEST)}
        for u, (members, n_unit) in units.items():
            for seed in SEEDS:
                others = before[~before["from"].isin(members | {addr})].sample(frac=1.0, random_state=seed)
                rnd, n_rnd = N.mail_docs(others["body"], tok, n_unit, set(seen))
                mem = E.Memory(own + rnd)
                for i in range(E.N_TEST):
                    r, prompt = base[(a, i)], targets[(a, i)]["prompt"]
                    target, pl = r["target"], r["proposals"]["pld"]
                    prop[i][f"pld+own+rnd-{u}-s{seed}"] = [
                        pl[j] if pl[j] is not None else (mem.draft_ids(prompt + target[:j], 1) or [None])[0]
                        for j in range(len(target))]
                del mem
                print(f"{a:16s} {u:5s} seed {seed}: {n_rnd} random tokens (unit {n_unit})", flush=True)
        for i in range(E.N_TEST):
            rows.append({"author": a, "i": i, "proposals": prop[i]})
    with CONTROLS.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def controls_summary(n_boot=10000):
    import numpy as np

    base = {(r["author"], r["i"]): r for r in map(json.loads, N.PROPOSALS.open())}
    for path in (OUT, CONTROLS):
        for r in map(json.loads, path.open()):
            base[(r["author"], r["i"])]["proposals"].update(r["proposals"])
    keys = sorted(base)
    nn = np.array([len(base[k]["target"]) for k in keys], dtype=float)
    hits = {}
    for d in base[keys[0]]["proposals"]:
        hits[d] = np.array([sum(p == y for p, y in zip(base[k]["proposals"][d], base[k]["target"]))
                            for k in keys], dtype=float)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    print("Hit rate (%) of the unit memory and of its random controls (seed 0 = original control)")
    for unit, ctl0 in (("comm", "pld+own+rnd-comm"), ("socio", "pld+own+random")):
        test = f"pld+own+{unit}"
        ctls = [ctl0] + [f"pld+own+rnd-{unit}-s{s}" for s in SEEDS]
        rates = [100 * hits[c].sum() / nn.sum() for c in ctls]
        print(f"\n{test}: {100 * hits[test].sum() / nn.sum():.2f}; controls "
              + ", ".join(f"{x:.2f}" for x in rates) + f"; mean {np.mean(rates):.2f}, sd {np.std(rates, ddof=1):.2f}")
        mean_ctl = sum(hits[c] for c in ctls) / len(ctls)
        for name, b in [(c, hits[c]) for c in ctls] + [("mean of controls", mean_ctl)]:
            x = hits[test] - b
            obs = 100 * x.sum() / nn.sum()
            boot = 100 * x[idx].sum(1) / nn[idx].sum(1)
            lo, hi = np.percentile(boot, [2.5, 97.5])
            p = min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean()))
            wins = sum(sum(x[j] for j, k in enumerate(keys) if k[0] == au) > 0 for au in E.AUTHORS)
            print(f"  - {name:26s} {obs:+6.2f}  [{lo:+6.2f}, {hi:+6.2f}]  p={p:.4f}  {wins}/6")


if __name__ == "__main__":
    {"prepare": prepare, "summary": summary, "controls": controls,
     "controls-summary": controls_summary}[sys.argv[1]]()
