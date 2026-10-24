"""Personalisation pilot for edge drafting: does a personal memory on the device
raise acceptance on its owner's emails?

Setting: a person writes emails; an edge drafter proposes tokens, a cloud
verifier (Qwen2.5-7B-Instruct) checks them losslessly. The edge device holds
the owner's sent mail, so a token n-gram memory built from it can draft the
owner's phrasing (greetings, sign-offs, recurring formulas).

Data: Enron sent-mail folders (corbt/enron-emails), six prolific authors.
Bodies are deduplicated and cut at quoted or forwarded text. Per author the
last 20 emails of at least 60 words are test emails; the history is every
earlier email. Each test email gives an opening (its first 30 words) and a
target continuation (at most 300 Qwen tokens), three ways:

  real     the author's own continuation (a cloud model that writes like the
           owner, e.g. one fine-tuned on their mail; upper bound)
  qwen     Qwen's greedy continuation of the opening (generic cloud model)
  style    Qwen's greedy continuation with five of the author's latest
           history emails in the prompt as style examples

Acceptance is replayed teacher-forced on the target: per round the drafter
proposes up to k tokens given the context so far, the longest matching prefix
is accepted plus one verifier token. tau = target tokens / rounds (tokens per
verifier pass), as in the live runs; under lossless greedy acceptance the
replay equals live decoding up to fp16 numerics.

Drafters, tried in order until one proposes (k = 8, Olifant 4):
  pld        prompt lookup over prompt + generated text (most recent match)
  own-N      n-gram memory (orders 6 down to 2) of the author's N latest
             history emails, N in 10, 30, 100, 300, 1000, all
  other      the same with 1000 emails of a different author (domain control)
  olifant    generic IGTree (olifant-wikitext)

    python scripts/enron_personal_pilot.py prepare    # select emails, Qwen targets (GPU)
    python scripts/enron_personal_pilot.py score      # replay drafters (CPU, timblserver)
    python scripts/enron_personal_pilot.py summary

Output: results/edge_study/enron_{emails,targets,scores}.jsonl.
"""
from __future__ import annotations

import glob
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lenient_live as L  # noqa: E402
from olifant_speculative.draft_models.prompt_lookup_ref import PromptLookupRefDraftModel  # noqa: E402

AUTHORS = ["kay.mann", "vince.kaminski", "jeff.dasovich", "sara.shackleton",
           "chris.germany", "tana.jones"]
N_TEST, OPEN_WORDS, MIN_WORDS, N_STYLE = 20, 30, 60, 5
SIZES = [10, 30, 100, 300, 1000, "all"]
K, K_OLI, MAX_ORDER, MIN_ORDER = 8, 4, 6, 2
EMAILS = L.STUDY / "enron_emails.jsonl"
TARGETS = L.STUDY / "enron_targets.jsonl"
SCORES = L.STUDY / "enron_scores.jsonl"
CUT = re.compile(r"^\s*(-+ ?Original Message|-+ ?Forwarded by|-{5,}|_{5,}|From:\s|To:\s|>)"
                 r"|^.*\S@\S+ on \d\d/\d\d/\d{2,4}", re.M)
STACKS = (["pld", "olifant", "pld+olifant"]
          + [f"own-{n}" for n in SIZES] + [f"pld+own-{n}" for n in SIZES]
          + ["pld+other", "pld+own-all+olifant", "pld+other+olifant"])


def clean(body):
    m = CUT.search(body)
    body = body[: m.start()] if m else body
    return re.sub(r"\n{3,}", "\n\n", body).strip()


def select():
    """Per author: history (date order) and test emails, deduplicated."""
    import pandas as pd

    fs = sorted(glob.glob(str(Path.home() / ".cache/huggingface/hub/datasets--corbt--enron-emails"
                              "/snapshots/*/data/*.parquet")))
    df = pd.concat([pd.read_parquet(f, columns=["from", "date", "subject", "body", "file_name"])
                    for f in fs])
    df = df[df.file_name.str.contains("sent", regex=False)]
    out = {}
    for a in AUTHORS:
        d = df[df["from"] == f"{a}@enron.com"].sort_values("date")
        seen, mails = set(), []
        for r in d.itertuples():
            body = clean(r.body)
            key = " ".join(body.split())
            if len(key.split()) < 5 or key in seen:
                continue
            seen.add(key)
            mails.append({"date": str(r.date), "subject": r.subject or "", "body": body})
        test_idx = [i for i, m in enumerate(mails) if len(m["body"].split()) >= MIN_WORDS][-N_TEST:]
        cut = test_idx[0]
        out[a] = {"history": mails[:cut], "test": [mails[i] for i in test_idx]}
        print(f"{a:16s} {len(mails):5d} unique, history {cut}, test {len(test_idx)} "
              f"({mails[cut]['date'][:10]} .. {mails[-1]['date'][:10]})", flush=True)
    return out


def opening(body):
    """First OPEN_WORDS words, keeping the original whitespace."""
    m = list(re.finditer(r"\S+", body))[OPEN_WORDS - 1]
    return body[: m.end()], body[m.end():]


def prompt(author, subject, opening_text, examples=()):
    name = author.split(".")[0].capitalize()
    ex = "".join(f"<example>\nSubject: {e['subject']}\n\n{' '.join(e['body'].split()[:150])}\n</example>\n\n"
                 for e in examples)
    if ex:
        ex = f"Earlier emails by {name}, for style:\n\n{ex}"
    return (f"{ex}Continue this email by {name}, who works at Enron. Write only the rest "
            f"of the email, in the same voice.\n\nSubject: {subject}\n\n{opening_text}")


def prepare():
    data = select()
    with EMAILS.open("w", encoding="utf-8") as f:
        for a, d in data.items():
            f.write(json.dumps({"author": a, **d}) + "\n")
    done = set()
    if TARGETS.exists():
        done = {(r["author"], r["i"], r["kind"]) for r in map(json.loads, TARGETS.open())}
    ver = L.Verifier()
    torch = ver.torch
    for a, d in data.items():
        style = d["history"][-N_STYLE:]
        for i, m in enumerate(d["test"]):
            op, rest = opening(m["body"])
            for kind in ("real", "qwen", "style"):
                if (a, i, kind) in done:
                    continue
                user = prompt(a, m["subject"], op, style if kind == "style" else ())
                ids = ver.chat_ids(user)
                if kind == "real":
                    toks = ver.tok.encode(rest, add_special_tokens=False)[: L.MAX_TOKENS]
                else:
                    with torch.no_grad():
                        g = ver.model.generate(torch.tensor([ids], device="mps"), do_sample=False,
                                               max_new_tokens=L.MAX_TOKENS,
                                               pad_token_id=ver.tok.eos_token_id)
                    toks = [t for t in g[0, len(ids):].tolist() if t not in ver.eos]
                    ver.release()
                with TARGETS.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"author": a, "i": i, "kind": kind, "prompt": ids,
                                        "user": user, "target": toks,
                                        "text": ver.tok.decode(toks)}) + "\n")
                print(f"  {a:16s} {i:2d} {kind:5s} {len(toks):4d} tok", flush=True)


class Memory:
    """Token n-gram memory over a person's emails: longest match, orders
    MAX_ORDER down to MIN_ORDER, most frequent continuation; no unigram fallback."""

    def __init__(self, docs):
        self.next = defaultdict(Counter)
        for t in docs:
            for i in range(1, len(t)):
                for n in range(MIN_ORDER, min(MAX_ORDER, i) + 1):
                    self.next[tuple(t[i - n:i])][t[i]] += 1

    def draft_ids(self, ctx, k):
        ctx, out = list(ctx), []
        for _ in range(k):
            for n in range(min(MAX_ORDER, len(ctx)), MIN_ORDER - 1, -1):
                c = self.next.get(tuple(ctx[-n:]))
                if c:
                    x = c.most_common(1)[0][0]
                    break
            else:
                break
            out.append(x)
            ctx.append(x)
        return out


def replay(target, prompt_ids, drafters):
    """Teacher-forced lossless acceptance: (rounds, accepted tokens by drafter)."""
    i, rounds, by = 0, 0, Counter()
    while i < len(target):
        ctx = prompt_ids + target[:i]
        room = min(K, len(target) - i - 1)
        draft, who = [], None
        for name, d in drafters:
            if room <= 0:
                break
            draft = d(ctx, i, min(K_OLI if name == "olifant" else K, room))
            if draft:
                who = name
                break
        a = 0
        while a < len(draft) and draft[a] == target[i + a]:
            a += 1
        by[who] += a
        i += a + 1
        rounds += 1
    return rounds, by


def score():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(L.MODEL)
    data = {r["author"]: r for r in map(json.loads, EMAILS.open())}
    targets = [json.loads(l) for l in TARGETS.open()]
    done = set()
    if SCORES.exists():
        done = {(r["author"], r["i"], r["kind"]) for r in map(json.loads, SCORES.open())}
    todo = [t for t in targets if (t["author"], t["i"], t["kind"]) not in done]
    print(f"{len(todo)} targets to score", flush=True)
    if not todo:
        return
    enc = {}
    for a, d in data.items():
        enc[a] = [tok.encode(m["body"], add_special_tokens=False) for m in d["history"]]
    oli = L.OlifantDrafter("olifant-wikitext", tok)
    pld = PromptLookupRefDraftModel(3, "recent")
    mems = {}
    for t in todo:
        a = t["author"]
        if a not in mems:
            other = AUTHORS[(AUTHORS.index(a) + 1) % len(AUTHORS)]
            mems = {a: {f"own-{n}": Memory(enc[a] if n == "all" else enc[a][-n:]) for n in SIZES}}
            mems[a]["other"] = Memory(enc[other][-1000:])
        mem = mems[a]
        cache = {}

        def olifant(ctx, i, k, _t=t):
            if i not in cache:  # the context at position i is fixed (teacher forcing)
                cache[i] = oli.draft(_t["user"], _t["target"][:i], K_OLI)
            return cache[i][:k]

        fns = {"pld": lambda ctx, i, k: pld.draft_ids(ctx, k), "olifant": olifant,
               **{n: (lambda m: lambda ctx, i, k: m.draft_ids(ctx, k))(m) for n, m in mem.items()}}
        res = {}
        for s in STACKS:
            names = s.split("+")
            rounds, by = replay(t["target"], t["prompt"], [(n, fns[n]) for n in names])
            res[s] = {"rounds": rounds, "tau": len(t["target"]) / max(rounds, 1),
                      "by": {k or "none": v for k, v in by.items()}}
        with SCORES.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"author": a, "i": t["i"], "kind": t["kind"],
                                "n_tokens": len(t["target"]), "stacks": res}) + "\n")
        print(f"  {a:16s} {t['i']:2d} {t['kind']:5s} " + " ".join(
            f"{s}={res[s]['tau']:.2f}" for s in ("pld", "pld+olifant", "pld+own-all",
                                                 "pld+other", "pld+own-all+olifant")), flush=True)
    oli.close()


def summary():
    rows = [json.loads(l) for l in SCORES.open()]
    print("tau = target tokens per verifier pass (pooled: total tokens / total rounds); "
          "lossless, teacher-forced")
    for kind in ("real", "qwen", "style", "lora", "lora-long", "lora60"):
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        print(f"\n== {kind} ({len(rs)} emails) ==")
        print(f"{'stack':22s} {'all':>5s} " + " ".join(f"{a.split('.')[1][:8]:>8s}" for a in AUTHORS))
        for s in STACKS:
            def tau(sel):
                return sum(r["n_tokens"] for r in sel) / max(sum(r["stacks"][s]["rounds"] for r in sel), 1)
            print(f"{s:22s} {tau(rs):5.2f} " + " ".join(
                f"{tau([r for r in rs if r['author'] == a]):8.2f}" for a in AUTHORS))


if __name__ == "__main__":
    {"prepare": prepare, "score": score, "summary": summary}[sys.argv[1]]()
