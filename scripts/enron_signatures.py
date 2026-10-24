"""How much of the personal-memory gain in the Enron pilot is signatures and
sign-offs, and how much survives a length match?

1. Signature stripping. Per author, a line is boilerplate if it occurs in at
   least max(5, 1%) of the author's history emails (signature blocks, "Thanks,",
   "Kay"). Every email (history and targets) loses its trailing run of
   boilerplate and empty lines. Memories are rebuilt from the stripped history
   and the replay of enron_personal_pilot.py is repeated on the stripped
   targets (re-encoded), next to the same replay on the original ones.
2. Length match. The lora targets are short; "real-prefix" is the author's
   real continuation cut to the length of the lora continuation of the same
   opening, so lora and real can be compared at equal length. The
   length-matched lora targets themselves ("lora-long") are scored as a kind,
   and so are the targets of adapters trained only on 60+ word emails
   ("lora60", with its own "real-prefix60").

Drafter stacks: pld, pld+other, pld+own-all (no Olifant; CPU only).

    python scripts/enron_signatures.py            # replay and summary
    python scripts/enron_signatures.py --summary

Output: results/edge_study/enron_signatures.jsonl.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import enron_personal_pilot as E  # noqa: E402
import lenient_live as L  # noqa: E402
from olifant_speculative.draft_models.prompt_lookup_ref import PromptLookupRefDraftModel  # noqa: E402

OUT = L.STUDY / "enron_signatures.jsonl"
KINDS = ["real", "qwen", "style", "lora", "lora-long", "lora60", "real-prefix", "real-prefix60"]
STACKS = ["pld", "pld+other", "pld+own-all"]
MIN_EMAILS, MIN_SHARE = 5, 0.01
STAMP = re.compile(r"^\s*\d\d/\d\d/\d{2,4} \d\d:\d\d [AP]M\s*$")


def norm(line):
    return " ".join(line.split())


def boilerplate(history):
    df = Counter(l for m in history for l in {norm(x) for x in m["body"].splitlines()} if l)
    thr = max(MIN_EMAILS, MIN_SHARE * len(history))
    return {l for l, c in df.items() if c >= thr}


def strip(text, bp):
    lines = text.splitlines()
    for j, line in enumerate(lines):  # quoted-mail header the pilot's cut missed
        if j and STAMP.match(line):
            lines = lines[:j - 1]
            break
    while lines and (not norm(lines[-1]) or norm(lines[-1]) in bp):
        lines.pop()
    if lines:  # sign-off on the last line of text ("... talk soon.  Thanks.  Sara")
        last = norm(lines[-1])
        for b in sorted((b for b in bp if len(b.split()) <= 4), key=len, reverse=True):
            if last.endswith(" " + b):
                lines[-1] = last[: -len(b) - 1]
                break
    return "\n".join(lines)


def run():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(L.MODEL)
    data = {r["author"]: r for r in map(json.loads, E.EMAILS.open())}
    targets = [json.loads(l) for l in E.TARGETS.open()]
    by_key = {(t["author"], t["i"], t["kind"]): t for t in targets}
    for t in [t for t in targets if t["kind"] in ("lora", "lora60")]:
        r = by_key[(t["author"], t["i"], "real")]
        k = "real-prefix" + t["kind"][4:]
        by_key[(t["author"], t["i"], k)] = {**r, "kind": k, "target": r["target"][:len(t["target"])]}
    bps = {a: boilerplate(d["history"]) for a, d in data.items()}
    enc = {}
    for a, d in data.items():
        orig = [tok.encode(m["body"], add_special_tokens=False) for m in d["history"]]
        stripped = [tok.encode(strip(m["body"], bps[a]), add_special_tokens=False) for m in d["history"]]
        enc[a] = {"as-is": orig, "stripped": stripped}
        n0, n1 = sum(map(len, orig)), sum(map(len, stripped))
        print(f"{a:16s} {len(bps[a]):4d} boilerplate lines; history tokens stripped {100 * (1 - n1 / n0):.1f}%",
              flush=True)
    pld = PromptLookupRefDraftModel(3, "recent")
    rows = []
    for a in E.AUTHORS:
        other = E.AUTHORS[(E.AUTHORS.index(a) + 1) % len(E.AUTHORS)]
        for mode in ("as-is", "stripped"):
            own = E.Memory(enc[a][mode])
            oth = E.Memory(enc[other][mode][-1000:])
            fns = {"pld": lambda ctx, i, k: pld.draft_ids(ctx, k),
                   "own-all": lambda ctx, i, k: own.draft_ids(ctx, k),
                   "other": lambda ctx, i, k: oth.draft_ids(ctx, k)}
            for (au, i, kind), t in sorted(by_key.items()):
                if au != a or kind not in KINDS:
                    continue
                target = t["target"]
                if mode == "stripped":
                    text = tok.decode(target)
                    target = tok.encode(strip(text, bps[a]), add_special_tokens=False)
                if not target:
                    continue
                res = {s: E.replay(target, t["prompt"], [(n, fns[n]) for n in s.split("+")])[0]
                       for s in STACKS}
                rows.append({"author": a, "i": i, "kind": kind, "mode": mode, "n_tokens": len(target),
                             "n_orig": len(t["target"]), "rounds": res})
        print(f"  {a} done", flush=True)
    with OUT.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def summary():
    rows = [json.loads(l) for l in OUT.open()]
    print("tau = target tokens per verifier pass (pooled), lossless teacher-forced; as-is = original "
          "history and targets, stripped = trailing signature/sign-off lines removed from both; "
          "cut% = target tokens removed by stripping; own-other = gain of own over other memory")
    for sel_name, keep in [("all authors", lambda r: True),
                           ("without Shackleton", lambda r: r["author"] != "sara.shackleton")]:
        print(f"\n== {sel_name} ==\n{'kind':12s} {'mode':9s} {'n':>4s} {'cut%':>5s} "
              + " ".join(f"{s:>12s}" for s in STACKS) + f" {'own-other':>9s}")
        for kind in KINDS:
            for mode in ("as-is", "stripped"):
                rs = [r for r in rows if r["kind"] == kind and r["mode"] == mode and keep(r)]
                if not rs:
                    continue
                tok = sum(r["n_tokens"] for r in rs)
                orig = sum(r["n_orig"] for r in rs if r["mode"] == mode)
                taus = {s: tok / sum(r["rounds"][s] for r in rs) for s in STACKS}
                print(f"{kind:12s} {mode:9s} {len(rs):4d} {100 * (1 - tok / orig):5.1f} "
                      + " ".join(f"{taus[s]:12.2f}" for s in STACKS)
                      + f" {taus['pld+own-all'] - taus['pld+other']:+9.2f}")
    print("\nPer author, pld+own-all minus pld+other (as-is -> stripped):")
    for kind in ("real", "lora", "lora60"):
        cells = []
        for a in E.AUTHORS:
            g = []
            for mode in ("as-is", "stripped"):
                rs = [r for r in rows if r["kind"] == kind and r["mode"] == mode and r["author"] == a]
                if not rs:
                    break
                tok = sum(r["n_tokens"] for r in rs)
                g.append(tok / sum(r["rounds"]["pld+own-all"] for r in rs)
                         - tok / sum(r["rounds"]["pld+other"] for r in rs))
            if len(g) == 2:
                cells.append(f"{a.split('.')[1][:8]} {g[0]:+.2f}->{g[1]:+.2f}")
        if cells:
            print(f"  {kind:10s} " + "  ".join(cells))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if not args.summary:
        run()
    summary()


if __name__ == "__main__":
    main()
