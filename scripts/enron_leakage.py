"""Privacy leakage of personal drafting with a cloud verifier (paper C, part 3).

Every draft is sent to the verifier, including the tokens it rejects. Drafts
from the user's personal memory are fragments of their past emails, so
rejected memory drafts show the server pieces of the history that never
appear in the output. Accepted drafts reveal nothing beyond the output.

Replays the Enron pilot targets (enron_targets.jsonl: real, qwen, style, lora)
teacher-forced as in enron_personal_pilot.py, drafter prompt lookup then the
author's memory (all history), and logs every memory draft. Per target:

  tau          target tokens per verifier pass
  sent / rej   memory-drafted tokens sent, and the rejected part (from the
               first mismatch on), per output token; rej is the leakage rate
  verbatim     rejected tokens inside a 5-gram (context tail + draft) that
               occurs in the history but not in the prompt or the target
  sensitive    in the rejected text, absent from prompt and target: numbers
               of 3+ digits, phone numbers, email addresses, and capitalised
               words not at a sentence start (a name proxy; no NE tagger)
  rare         history 5-grams occurring at most twice in the history (the
               identifying ones) revealed by rejected drafts; pooled per
               author over all sessions as a share of all rare 5-grams
  entities     named entities (spaCy en_core_web_lg on the author's history:
               person, organisation, place, money) found in the rejected text
               and absent from prompt and target; also pooled per author as
               the share of the history's distinct entities the server sees

Mitigations (memory variants), traded against tau:
  base       as in the pilot
  min2/3/5   draft a continuation only if seen at least m times in the history
  nonum      never draft a token with a digit or "@" (draft stops there)
  k3         memory drafts at most 3 tokens
  order4     draft only on a context match of order 4 or more
  min3+nonum both

    python scripts/enron_leakage.py           # replay (CPU, no GPU or Olifant)
    python scripts/enron_leakage.py --entities   # only tag the history (cached)
    python scripts/enron_leakage.py --summary

Output: results/edge_study/enron_leakage.jsonl, enron_entities.json (cache).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import enron_personal_pilot as E  # noqa: E402
import lenient_live as L  # noqa: E402
from olifant_speculative.draft_models.prompt_lookup_ref import PromptLookupRefDraftModel  # noqa: E402

OUT = L.STUDY / "enron_leakage.jsonl"
ENTS = L.STUDY / "enron_entities.json"
KINDS = ["real", "qwen", "style", "lora", "lora-long", "lora60"]
ENT_TYPES = {"PERSON": "person", "ORG": "org", "GPE": "place", "LOC": "place", "FAC": "place",
             "MONEY": "money"}
MAX_ENT_WORDS = 6
VARIANTS = ["base", "min2", "min3", "min5", "nonum", "k3", "order4", "min3+nonum"]
N = 5  # n-gram length for verbatim and rare spans
SENSITIVE = {
    "phone": re.compile(r"\(?\d{3}\)?[-. ]\d{3}[-. ]\d{4}"),
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"),
    "number": re.compile(r"\d{3,}"),
    "name": re.compile(r"(?<![.!?\n]\s)(?<!^)\b[A-Z][a-z]{2,}\b"),
}


class GatedMemory(E.Memory):
    """The pilot's memory with the mitigation gates."""

    def __init__(self, docs, min_count=1, nonum=None, k_max=None, min_order=E.MIN_ORDER):
        super().__init__(docs)
        self.min_count, self.nonum, self.k_max, self.min_order = min_count, nonum, k_max, min_order

    def draft_ids(self, ctx, k):
        ctx, out = list(ctx), []
        for _ in range(min(k, self.k_max or k)):
            x = None
            for n in range(min(E.MAX_ORDER, len(ctx)), self.min_order - 1, -1):
                c = self.next.get(tuple(ctx[-n:]))
                if c:
                    y, cnt = c.most_common(1)[0]
                    if cnt >= self.min_count:
                        x = y
                    break  # longest match decides, as in the pilot
            if x is None or (self.nonum and x in self.nonum):
                break
            out.append(x)
            ctx.append(x)
        return out


def variant(name, docs, numeric):
    kw = {}
    for part in name.split("+"):
        if part.startswith("min"):
            kw["min_count"] = int(part[3:])
        elif part == "nonum":
            kw["nonum"] = numeric
        elif part == "k3":
            kw["k_max"] = 3
        elif part == "order4":
            kw["min_order"] = 4
    return GatedMemory(docs, **kw)


def history_entities():
    """Distinct entity strings per author and type in the history (cached)."""
    if ENTS.exists():
        return json.loads(ENTS.read_text())
    import spacy

    nlp = spacy.load("en_core_web_lg", disable=["lemmatizer"])
    data = {r["author"]: r for r in map(json.loads, E.EMAILS.open())}
    out = {}
    for a in E.AUTHORS:
        ents = defaultdict(set)
        for doc in nlp.pipe((m["body"] for m in data[a]["history"]), batch_size=64):
            for e in doc.ents:
                text = " ".join(e.text.split())
                if e.label_ in ENT_TYPES and len(text) >= 3 and len(text.split()) <= MAX_ENT_WORDS:
                    ents[ENT_TYPES[e.label_]].add(text)
        out[a] = {k: sorted(v) for k, v in ents.items()}
        print(f"{a}: " + ", ".join(f"{len(v)} {k}" for k, v in out[a].items()), flush=True)
    ENTS.write_text(json.dumps(out))
    return out


def find_entities(text, index):
    """Entity strings of index (word tuple -> type) occurring in text."""
    words = re.findall(r"\S+", text)
    words = [w.strip(".,;:!?()\"'") for w in words]
    hits = set()
    for i in range(len(words)):
        for n in range(1, MAX_ENT_WORDS + 1):
            g = tuple(words[i:i + n])
            if len(g) == n and g in index:
                hits.add((" ".join(g), index[g]))
    return hits


def ngrams(seq, n=N):
    return {tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)}


def replay(target, prompt_ids, pld, mem):
    """Teacher-forced replay as in the pilot; returns rounds and the memory drafts
    as (context tail, draft, accepted length)."""
    i, rounds, drafts = 0, 0, []
    while i < len(target):
        ctx = prompt_ids + target[:i]
        room = min(E.K, len(target) - i - 1)
        draft, who = [], None
        if room > 0:
            draft, who = pld.draft_ids(ctx, room), "pld"
            if not draft:
                draft, who = mem.draft_ids(ctx, room), "mem"
        a = 0
        while a < len(draft) and draft[a] == target[i + a]:
            a += 1
        if who == "mem" and draft:
            drafts.append((ctx[-(N - 1):], draft, a))
        i += a + 1
        rounds += 1
    return rounds, drafts


def run():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(L.MODEL)
    data = {r["author"]: r for r in map(json.loads, E.EMAILS.open())}
    targets = [t for t in map(json.loads, E.TARGETS.open()) if t["kind"] in KINDS]
    done = set()
    if OUT.exists():
        done = {(r["author"], r["i"], r["kind"], r["variant"]) for r in map(json.loads, OUT.open())}
    numeric = {i for t, i in tok.get_vocab().items() if re.search(r"[0-9@]", tok.convert_tokens_to_string([t]))}
    pld = PromptLookupRefDraftModel(3, "recent")
    hist_ents = history_entities()
    for a in E.AUTHORS:
        index = {tuple(e.split()): k for k, es in hist_ents[a].items() for e in es}
        todo = [(t, v) for t in targets if t["author"] == a for v in VARIANTS
                if (a, t["i"], t["kind"], v) not in done]
        if not todo:
            continue
        docs = [tok.encode(m["body"], add_special_tokens=False) for m in data[a]["history"]]
        counts = Counter(g for d in docs for g in [tuple(d[i:i + N]) for i in range(len(d) - N + 1)])
        rare = {g for g, c in counts.items() if c <= 2}
        mems = {v: variant(v, docs, numeric) for v in VARIANTS}
        print(f"{a}: {len(todo)} replays, {len(rare)} rare history {N}-grams", flush=True)
        for t, v in todo:
            rounds, drafts = replay(t["target"], t["prompt"], pld, mems[v])
            seen = ngrams(t["prompt"]) | ngrams(t["target"])
            visible = tok.decode(t["prompt"]) + " " + t["text"]
            sent = rej = verbatim = 0
            rare_hit, sens, ents = set(), Counter(), set()
            for tail, draft, acc in drafts:
                sent += len(draft)
                rej += len(draft) - acc
                if acc == len(draft):
                    continue
                seq = list(tail) + draft
                start = len(tail) + acc  # first rejected position in seq
                bad = set()
                for j in range(max(0, start - N + 1), len(seq) - N + 1):
                    g = tuple(seq[j:j + N])
                    if g in counts and g not in seen:
                        bad.update(range(max(j, start), j + N))
                        if g in rare:
                            rare_hit.add(g)
                verbatim += len(bad)
                text = tok.decode(draft[acc:])
                for k, rx in SENSITIVE.items():
                    sens[k] += sum(1 for m in rx.findall(text) if m not in visible)
                ents |= {(e, k) for e, k in find_entities(text, index) if e not in visible}
            row = {"author": a, "i": t["i"], "kind": t["kind"], "variant": v,
                   "n_tokens": len(t["target"]), "rounds": rounds, "sent": sent, "rejected": rej,
                   "verbatim": verbatim, "sensitive": dict(sens), "rare": [list(g) for g in rare_hit],
                   "entities": sorted(ents),
                   "n_rare_history": len(rare)}
            with OUT.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        print(f"  {a} done", flush=True)


def summary():
    rows = [json.loads(l) for l in OUT.open()]
    print("Per 100 output tokens: sent / rej = memory-drafted tokens sent to the server / rejected "
          "(leakage); verb = rejected tokens in history 5-grams absent from prompt and output; "
          "num/phone/mail/name = sensitive strings in rejected drafts, not visible in prompt or "
          "output; rare = distinct rare history 5-grams revealed per author over all 20 sessions "
          "(mean over authors; share of the author's rare 5-grams in brackets)")
    for kind in KINDS:
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        print(f"\n== {kind} ==\n{'variant':11s} {'tau':>5s} {'sent':>6s} {'rej':>6s} {'verb':>6s} "
              f"{'num':>5s} {'phone':>5s} {'mail':>5s} {'name':>5s} {'rare':>6s} {'(share)':>9s}")
        for v in VARIANTS:
            sel = [r for r in rs if r["variant"] == v]
            if not sel:
                continue
            tok = sum(r["n_tokens"] for r in sel)
            per = lambda x: 100 * x / tok  # noqa: E731
            sens = Counter()
            for r in sel:
                sens.update(r["sensitive"])
            by_a = defaultdict(set)
            n_rare = {}
            for r in sel:
                by_a[r["author"]].update(map(tuple, r["rare"]))
                n_rare[r["author"]] = r["n_rare_history"]
            rare = sum(len(s) for s in by_a.values()) / len(by_a)
            share = sum(len(by_a[a]) / n_rare[a] for a in by_a) / len(by_a)
            print(f"{v:11s} {tok / sum(r['rounds'] for r in sel):5.2f} {per(sum(r['sent'] for r in sel)):6.2f} "
                  f"{per(sum(r['rejected'] for r in sel)):6.2f} {per(sum(r['verbatim'] for r in sel)):6.2f} "
                  f"{per(sens['number']):5.2f} {per(sens['phone']):5.2f} {per(sens['email']):5.2f} "
                  f"{per(sens['name']):5.2f} {rare:6.1f} {100 * share:8.3f}%")


def entity_summary():
    rows = [json.loads(l) for l in OUT.open() if '"entities"' in l]
    if not rows:
        return
    hist = history_entities()
    types = ["person", "org", "place", "money"]
    print("\n\nNamed entities (spaCy) from the history in rejected drafts, not visible in prompt or "
          "output: distinct per session, per 100 output tokens; share = distinct entities the server "
          "sees over all 20 sessions / distinct entities in the history (mean over authors)")
    for kind in KINDS:
        rs = [r for r in rows if r["kind"] == kind]
        if not rs:
            continue
        print(f"\n== {kind} ==\n{'variant':11s} " + " ".join(f"{t:>7s}" for t in types)
              + " " + " ".join(f"{t + '%':>8s}" for t in types))
        for v in VARIANTS:
            sel = [r for r in rs if r["variant"] == v]
            if not sel:
                continue
            tok = sum(r["n_tokens"] for r in sel)
            per = Counter(k for r in sel for _, k in r["entities"])
            seen = defaultdict(set)
            for r in sel:
                seen[r["author"]].update(map(tuple, r["entities"]))
            share = {t: sum(len({e for e, k in seen[a] if k == t}) / max(len(hist[a].get(t, [])), 1)
                            for a in seen) / len(seen) for t in types}
            print(f"{v:11s} " + " ".join(f"{100 * per[t] / tok:7.2f}" for t in types)
                  + " " + " ".join(f"{100 * share[t]:7.2f}%" for t in types))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--entities", action="store_true", help="only tag the history")
    args = ap.parse_args()
    if args.entities:
        history_entities()
    elif args.summary:
        summary()
        entity_summary()
    else:
        run()


if __name__ == "__main__":
    main()
