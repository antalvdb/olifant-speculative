#!/usr/bin/env python3
"""Redundancy statistics for the three INLG test domains.

Camera-ready response to Reviewer au6a: quantify how repetitive/predictable
each test domain's text is, so the acceptance gap can be split into
(a) text characteristics (across-domain differences) and
(b) the memory-based method (within-domain, same-text differences between
    draft models).

Runs on the evaluation texts in results/results_nodist.references.json:
the plain-decoding 100-token continuations. Decoding is output-preserving,
so these are exactly the texts on which every strategy's acceptance was
measured.

Metrics per domain (token 4-grams, Mistral tokenizer, matching the draft
models' context window):
  - within-text repeated 4-gram rate: mean fraction of a text's 4-grams
    already seen earlier in the same text
  - cross-document 4-gram overlap: mean fraction of a text's distinct
    4-grams that also occur in at least one OTHER text of the same domain
    (boilerplate measure)
  - distinct-token ratio (type/token, per text, averaged)
  - gzip compression ratio of the domain's concatenated text (bytes out/in;
    lower = more redundant)

Usage:
  /Users/antalb/opt/miniconda3/envs/ml3.12/bin/python scripts/redundancy_stats.py
"""
from __future__ import annotations

import gzip
import json
import statistics
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

REFS = Path(__file__).parent.parent / "results" / "results_nodist.references.json"
OUT = Path(__file__).parent.parent / "results" / "redundancy_stats.csv"
N = 4  # n-gram order, matches the Olifant context window


def ngrams(toks: list[int], n: int) -> list[tuple[int, ...]]:
    return [tuple(toks[i : i + n]) for i in range(len(toks) - n + 1)]


def main() -> None:
    tok = AutoTokenizer.from_pretrained("mistralai/Mistral-7B-v0.1")
    refs = json.loads(REFS.read_text())

    by_task: dict[str, list[str]] = defaultdict(list)
    for pid, text in refs.items():
        by_task[pid.split("-")[0]].append(text)

    rows = []
    for task, texts in sorted(by_task.items()):
        tokenized = [tok.encode(t, add_special_tokens=False) for t in texts]
        gram_lists = [ngrams(ts, N) for ts in tokenized]

        # within-text repetition
        within = []
        for grams in gram_lists:
            if not grams:
                continue
            seen: set = set()
            rep = 0
            for g in grams:
                if g in seen:
                    rep += 1
                seen.add(g)
            within.append(rep / len(grams))

        # cross-document overlap: distinct grams of text i found in any other text
        distinct_sets = [set(g) for g in gram_lists]
        cross = []
        for i, s in enumerate(distinct_sets):
            if not s:
                continue
            others: set = set()
            for j, o in enumerate(distinct_sets):
                if j != i:
                    others |= o
            cross.append(len(s & others) / len(s))

        # type/token ratio
        ttr = [len(set(ts)) / len(ts) for ts in tokenized if ts]

        # gzip ratio on concatenated raw text
        blob = "\n".join(texts).encode("utf-8")
        gz = len(gzip.compress(blob, 9)) / len(blob)

        rows.append(
            dict(
                task=task,
                n_texts=len(texts),
                mean_tokens=round(statistics.mean(len(ts) for ts in tokenized), 1),
                within_rep4=round(statistics.mean(within), 4),
                cross_doc4=round(statistics.mean(cross), 4),
                ttr=round(statistics.mean(ttr), 4),
                gzip_ratio=round(gz, 4),
            )
        )

    header = list(rows[0].keys())
    with OUT.open("w") as fh:
        fh.write(",".join(header) + "\n")
        for r in rows:
            fh.write(",".join(str(r[h]) for h in header) + "\n")

    w = {h: max(len(h), max(len(str(r[h])) for r in rows)) for h in header}
    print("  ".join(h.ljust(w[h]) for h in header))
    for r in rows:
        print("  ".join(str(r[h]).ljust(w[h]) for h in header))
    print(f"\nwritten to {OUT}")


if __name__ == "__main__":
    main()
