"""Typo-level scores for the correction tasks of lenient_live.py: share of the
seeded typo words fixed and share of the other words kept, against the clean
source (word alignment). Separates real corrections from formatting changes
(Qwen normalises WikiText spacing such as "film , television").

    python scripts/lenient_live_typos.py
"""
import json, sys
from collections import defaultdict
from difflib import SequenceMatcher
from functools import lru_cache
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import lenient_live as L
import api_references_stage2 as s2


@lru_cache(maxsize=None)
def _sources():
    clean = L.clean_sources()
    refs = {(r["task"], r["prompt_id"]): r["user"] for r in map(json.loads, L.REFS.open())}
    return clean, refs


def score(task, pid, text):
    """(share of typo words fixed, share of other words kept, number of typos)."""
    clean, refs = _sources()
    src = clean[(task, pid)].split()
    inp = refs[(task, pid)][len(s2.CORRECT[task[-2:]]):].split()
    assert len(src) == len(inp)
    out = text.split()
    ok = [False] * len(src)
    for a, b, n in SequenceMatcher(None, src, out, autojunk=False).get_matching_blocks():
        for i in range(n):
            ok[a + i] = True
    typo = [i for i in range(len(src)) if src[i] != inp[i]]
    rest = [i for i in range(len(src)) if src[i] == inp[i]]
    return sum(ok[i] for i in typo) / len(typo), sum(ok[i] for i in rest) / len(rest), len(typo)


def main():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(L.MODEL)
    greedy = {(p["task"], p["prompt_id"]): p["greedy"] for p in L.load_prompts(10)}
    rows = [json.loads(l) for l in L.OUT.open()]
    rows += [json.loads(l) for l in (L.STUDY / "lenient_sampling_ref.jsonl").open()]  # drafter "none"
    agg = defaultdict(lambda: [0.0, 0.0, 0])
    g = defaultdict(lambda: [0.0, 0.0, 0])
    for r in rows:
        if not r["task"].startswith("correct"):
            continue
        f, p, n = score(r["task"], r["prompt_id"], r["text"])
        a = agg[(r["task"], r["drafter"], r["rule"])]
        a[0] += f; a[1] += p; a[2] += 1
        if r["drafter"] == "pld" and r["rule"] == "exact":
            gt = tok.decode(greedy[(r["task"], r["prompt_id"])], skip_special_tokens=True)
            f, p, _ = score(r["task"], r["prompt_id"], gt)
            b = g[r["task"]]; b[0] += f; b[1] += p; b[2] += 1
    for t in ("correct_en", "correct_nl"):
        b = g[t]
        print(f"\n== {t} ==  plain greedy: typos fixed {b[0]/b[2]:.3f}, other words kept {b[1]/b[2]:.3f}")
        print(f"{'drafter':12s} {'rule':16s} {'n':>3s} {'fixed':>6s} {'kept':>6s}")
        for d, ru in sorted(k[1:] for k in agg if k[0] == t):
            a = agg[(t, d, ru)]
            print(f"{d:12s} {ru:16s} {a[2]:3d} {a[0]/a[2]:6.3f} {a[1]/a[2]:6.3f}")


if __name__ == "__main__":
    main()
