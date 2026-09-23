"""Summarise the prompt-lookup vs session-memory grid (results/results_pld_kv.csv).

Prints, per task x k x arm: acceptance rate, mean accepted length (MAL, accepted
draft tokens per decoding step, the paper's definition), share of draft calls
that proposed nothing, throughput, paired per-prompt speedup over the
same-session plain baseline, and drafting overhead; all as mean +- sd over
prompts. Then the control: token-ngram in this run against the published
results/results_hybrid_kv.csv.

Usage: python scripts/analyze_pld_comparison.py [results_csv] [--md out.md]
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
ARMS = ["pld-earliest", "pld-recent", "token-ngram"]


def pm(series: pd.Series, digits: int = 2, scale: float = 1.0) -> str:
    return f"{series.mean() * scale:.{digits}f} ± {series.std() * scale:.{digits}f}"


def main() -> None:
    argv = sys.argv[1:]
    md_path = None
    if "--md" in argv:
        i = argv.index("--md")
        md_path = Path(argv[i + 1])
        del argv[i:i + 2]
    path = Path(argv[0]) if argv else ROOT / "results" / "results_pld_kv.csv"

    d = pd.read_csv(path)
    plain = d[d.strategy == "plain"].set_index("prompt_id")
    lines = [
        "| Task | k | Arm | n | Acc. % | MAL | Empty drafts % | tok/s | Speedup (paired) "
        "| Draft s/gen | Draft % of wall |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for task in d.task.unique():
        p = plain[plain.task == task]
        lines.append(f"| {task} | - | plain | {len(p)} | - | - | - | "
                     f"{pm(p.tokens_per_second)} | 1.00 | - | - |")
        for k in sorted(d[(d.task == task) & (d.k > 0)].k.unique()):
            for arm in ARMS:
                b = d[(d.task == task) & (d.k == k) & (d.strategy == arm)]
                if b.empty:
                    continue
                b = b.set_index("prompt_id")
                speedup = b.tokens_per_second / p.tokens_per_second.reindex(b.index)
                lines.append(
                    f"| {task} | {k} | {arm} | {len(b)} | {pm(b.acceptance_rate, 1, 100)} | "
                    f"{pm(b.mean_accepted_length)} | "
                    f"{pm(b.draft_empty / b.draft_calls.clip(lower=1), 1, 100)} | "
                    f"{pm(b.tokens_per_second)} | {pm(speedup, 3)} | "
                    f"{pm(b.draft_seconds, 4)} | "
                    f"{pm(b.draft_seconds / b.wall_time_seconds, 2, 100)} |")

    lines += ["", "Control: token-ngram and plain, this run vs published results_hybrid_kv.csv", "",
              "| Task | k | Strategy | Acc. % new / pub | MAL new / pub | tok/s new / pub "
              "| Speedup new / pub | Prompts with identical acc. |", "|---|---|---|---|---|---|---|---|"]
    pub = pd.read_csv(ROOT / "results" / "results_hybrid_kv.csv")
    for task in d.task.unique():
        pub_plain = pub[(pub.strategy == "plain") & (pub.task == task)]
        new_plain = plain[plain.task == task]
        lines.append(f"| {task} | - | plain | - | - | {new_plain.tokens_per_second.mean():.2f} / "
                     f"{pub_plain.tokens_per_second.mean():.2f} | - | - |")
        for k in sorted(d[(d.task == task) & (d.k > 0)].k.unique()):
            n = d[(d.task == task) & (d.k == k) & (d.strategy == "token-ngram")].set_index("prompt_id")
            o = pub[(pub.task == task) & (pub.k == k) & (pub.strategy == "token-ngram")].set_index("prompt_id")
            if n.empty:
                continue
            o = o.reindex(n.index)
            same = ((n.acceptance_rate - o.acceptance_rate).abs() < 1e-9).sum()
            pub_speed = o.tokens_per_second.mean() / pub_plain[pub_plain.k == k].tokens_per_second.mean()
            new_speed = n.tokens_per_second.mean() / new_plain.tokens_per_second.mean()
            lines.append(
                f"| {task} | {k} | token-ngram | {n.acceptance_rate.mean()*100:.1f} / "
                f"{o.acceptance_rate.mean()*100:.1f} | {n.mean_accepted_length.mean():.3f} / "
                f"{o.mean_accepted_length.mean():.3f} | {n.tokens_per_second.mean():.2f} / "
                f"{o.tokens_per_second.mean():.2f} | {new_speed:.3f} / {pub_speed:.3f} | "
                f"{same} of {len(n)} |")

    out = "\n".join(lines)
    print(out)
    if md_path:
        md_path.write_text(out + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
