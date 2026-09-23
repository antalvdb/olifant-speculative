"""Job B: exact token agreement of speculative output with greedy references.

Compares every saved speculative generation (results/results_pld_kv.ids.jsonl)
token by token against two non-speculative references from
results/token_agreement_refs.jsonl: HF generate() and the harness's own plain
loop. Reports the share of token-identical sequences, where divergent ones
first differ, and whether they reconverge (substitution) or split for good.

Usage: python scripts/analyze_token_agreement.py [--divergent-out FILE]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent


def first_divergence(a: list[int], b: list[int]) -> int | None:
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return None  # identical over the shared length


def reconverges(a: list[int], b: list[int], pos: int, window: int = 8) -> bool:
    """After diverging at pos, do the sequences share a run of `window` tokens
    at the same or a shifted offset within the remainder?"""
    tail_a, tail_b = a[pos + 1:], b[pos + 1:]
    grams = {tuple(tail_b[i:i + window]) for i in range(len(tail_b) - window + 1)}
    return any(tuple(tail_a[i:i + window]) in grams for i in range(len(tail_a) - window + 1))


def main() -> None:
    refs = {}
    for line in (ROOT / "results" / "token_agreement_refs.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        refs[r["prompt_id"]] = r

    hf_vs_plain = defaultdict(list)
    for r in refs.values():
        hf_vs_plain[r["task"]].append(first_divergence(r["hf_ids"], r["plain_ids"]))
    print("Reference vs reference: HF generate() vs harness plain loop")
    for task, divs in hf_vs_plain.items():
        same = sum(d is None for d in divs)
        pos = [d for d in divs if d is not None]
        print(f"  {task:13} identical {same}/{len(divs)}"
              + (f"  first divergence median {median(pos):.0f} (min {min(pos)}, max {max(pos)})" if pos else ""))

    rows = []
    for line in (ROOT / "results" / "results_pld_kv.ids.jsonl").read_text(encoding="utf-8").splitlines():
        g = json.loads(line)
        if "ids" not in g or g["prompt_id"] not in refs:
            continue
        ref = refs[g["prompt_id"]]
        rows.append({
            "strategy": g["strategy"], "task": g["task"], "k": g["k"],
            "prompt_id": g["prompt_id"], "ids": g["ids"],
            "div_plain": first_divergence(g["ids"], ref["plain_ids"]),
            "div_hf": first_divergence(g["ids"], ref["hf_ids"]),
        })
    print(f"\nSpeculative generations compared: {len(rows)}")

    for ref_name, key in (("harness plain loop", "div_plain"), ("HF generate()", "div_hf")):
        print(f"\nSpeculative vs {ref_name}")
        groups = defaultdict(list)
        for r in rows:
            groups[("ALL", "", "")].append(r)
            groups[(r["task"], "", "")].append(r)
            groups[("", r["strategy"], "")].append(r)
            groups[("", "", r["k"])].append(r)
        for (task, strat, k), rs in groups.items():
            same = sum(r[key] is None for r in rs)
            pos = [r[key] for r in rs if r[key] is not None]
            label = task or strat or f"k={k}"
            extra = (f"  first divergence: median {median(pos):.0f}, "
                     f"quartiles {sorted(pos)[len(pos)//4]}-{sorted(pos)[3*len(pos)//4]}") if pos else ""
            print(f"  {label:14} identical {same}/{len(rs)} = {100*same/len(rs):.1f}%{extra}")

    divergent = [r for r in rows if r["div_plain"] is not None]
    if divergent:
        rec = sum(reconverges(r["ids"], refs[r["prompt_id"]]["plain_ids"], r["div_plain"]) for r in divergent)
        print(f"\nDivergent vs plain loop: {len(divergent)}; share an 8-token run again after diverging: "
              f"{rec} ({100*rec/len(divergent):.0f}%); permanent splits: {len(divergent)-rec}")
        prompts = {r["prompt_id"] for r in divergent}
        print(f"Distinct prompts involved: {len(prompts)} of {len(refs)}")
    if "--divergent-out" in sys.argv:
        out = Path(sys.argv[sys.argv.index("--divergent-out") + 1])
        seen, cases = set(), []
        for r in divergent:
            k = (r["prompt_id"], r["div_plain"], r["ids"][r["div_plain"]])
            if k not in seen:
                seen.add(k)
                cases.append({"prompt_id": r["prompt_id"], "task": r["task"], "pos": r["div_plain"],
                              "spec_token": r["ids"][r["div_plain"]],
                              "ref_token": refs[r["prompt_id"]]["plain_ids"][r["div_plain"]],
                              "strategy": r["strategy"], "k": r["k"]})
        out.write_text(json.dumps(cases, indent=1), encoding="utf-8")
        print(f"Wrote {len(cases)} distinct divergence points to {out}")


if __name__ == "__main__":
    main()
