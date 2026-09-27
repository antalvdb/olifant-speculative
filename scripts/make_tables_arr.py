"""LaTeX tables for the ARR resubmission from the September 2026 experiments.

Writes docs/latex-arr/tables/tab_*.tex: tab:pld, tab:pld500, tab:energy,
tab:agree. Speedups are paired per prompt over the same-session plain
baseline, with 95% bootstrap intervals over prompts. Energy is power
integrated over each generation from the 1 Hz powermetrics log.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"
sys.path.insert(0, str(ROOT / "benchmarks"))
from energy_from_sweep import parse_power_log  # noqa: E402

rng = np.random.default_rng(0)
TASK = {"general_text": "General", "medical": "Medical", "legal": "Legal"}
ARM = {"pld-earliest": "Lookup, earliest", "pld-recent": "Lookup, most recent",
       "pld-gated-n2": "Lookup, 2-token floor", "pld-gated-n3": "Lookup, 3-token floor",
       "pld-gated-a1": "Lookup, agreement", "token-ngram": "Session memory",
       "token-ngram-gated": "Session memory, gated"}


def ci(x: np.ndarray) -> tuple[float, float]:
    b = rng.choice(x, (10000, len(x))).mean(1)
    return tuple(np.percentile(b, [2.5, 97.5]))


def speedup(d: pd.DataFrame, task: str, k: int, arm: str) -> pd.Series:
    p = d[(d.task == task) & (d.strategy == "plain")].set_index("prompt_id").tokens_per_second
    b = d[(d.task == task) & (d.k == k) & (d.strategy == arm)].set_index("prompt_id")
    return b.tokens_per_second / p.reindex(b.index)


def fmt_ci(s: pd.Series) -> str:
    lo, hi = ci(s.values)
    return f"{s.mean():.3f} {{\\scriptsize[{lo:.3f}, {hi:.3f}]}}"


def table_pld() -> str:
    grid = pd.read_csv(R / "results_pld_kv.csv")
    rerun = pd.read_csv(R / "results_pld_kv_rerun_general.csv")
    arms = ["pld-earliest", "pld-recent", "token-ngram"]
    rows = []
    for task in TASK:
        for k in (3, 5, 8):
            d = rerun if (task == "general_text" and k in (3, 8)) else grid
            S = {a: speedup(d, task, k, a) for a in arms}
            d21 = (S["pld-recent"] - S["pld-earliest"]).values
            d32 = (S["token-ngram"] - S["pld-recent"]).values
            cells = [fmt_ci(S[a]) for a in arms]
            deltas = []
            for dd in (d21, d32):
                lo, hi = ci(dd)
                star = "$^*$" if lo > 0 or hi < 0 else ""
                deltas.append(f"{dd.mean():+.3f}{star}")
            rows.append(f"{TASK[task]} & {k} & " + " & ".join(cells) + " & " + " & ".join(deltas) + r" \\")
    body = "\n".join(rows)
    return rf"""\begin{{table*}}[t]
\centering
\small
\begin{{tabular}}{{llrrrcc}}
\toprule
 & & \multicolumn{{3}}{{c}}{{Speedup over plain decoding}} & \multicolumn{{2}}{{c}}{{Difference}} \\
\cmidrule(lr){{3-5}} \cmidrule(lr){{6-7}}
Domain & $k$ & Lookup, earliest & Lookup, most recent & Session memory & recency & weighting \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\caption{{Prompt lookup decoding versus session memory, KV-cached Mistral-7B, 100-token
generations, 100 prompts per domain. Speedup is the per-prompt ratio to plain decoding in
the same session, mean with 95\% bootstrap interval over prompts. \emph{{recency}} is
most-recent minus earliest match (what recency alone buys); \emph{{weighting}} is session
memory minus most-recent lookup (what recency weighting and backoff add on top).
$^*$: interval excludes zero.}}
\label{{tab:pld}}
\end{{table*}}"""


def table_pld500() -> str:
    d = pd.read_csv(R / "results_pld_kv_500tok.csv")
    arms = ["pld-earliest", "pld-recent", "token-ngram", "token-ngram-gated"]
    rows = []
    for task in ("general_text", "legal"):
        for a in arms:
            b = d[(d.task == task) & (d.strategy == a)]
            s = speedup(d, task, 5, a)
            rows.append(f"{TASK[task]} & {ARM[a]} & {b.acceptance_rate.mean()*100:.1f} & "
                        f"{100*(b.draft_empty/b.draft_calls).mean():.0f} & "
                        f"{(b.n_tokens_generated/b.n_steps).mean():.2f} & {fmt_ci(s)} & "
                        f"{(b.draft_seconds/b.wall_time_seconds).mean()*100:.2f} \\\\")
        if task == "general_text":
            rows.append(r"\midrule")
    body = "\n".join(rows)
    return rf"""\begin{{table*}}[t]
\centering
\small
\begin{{tabular}}{{llrrrcr}}
\toprule
Domain & Drafter & Acc.\ \% & Abstain \% & Tok./step & Speedup & Draft \% wall \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\caption{{500-token generations, $k=5$, 30 prompts per domain. Acceptance is per
proposed token; \emph{{abstain}} is the share of draft calls that proposed nothing;
tokens per step counts verifier calls. The gate raises acceptance by abstaining, which
lowers tokens per step and speed.}}
\label{{tab:pld500}}
\end{{table*}}"""


def per_gen_energy(csv: Path, log: Path) -> pd.DataFrame:
    d = pd.read_csv(csv)
    S = parse_power_log(log)
    ts = np.array([t for t, _ in S]); w = np.array([x for _, x in S])
    def e(t0, t1):
        g = np.arange(t0, t1, 0.1); return np.interp(g, ts, w).sum() * 0.1
    d["Jtok"] = [e(a, a + b) / n * 100 for a, b, n in zip(d.timestamp, d.wall_time_seconds, d.n_tokens_generated)]
    return d


def table_energy() -> str:
    log = R / "olifant_power_pld_20260922.txt"
    d100 = per_gen_energy(R / "results_pld_kv_gated.csv", log)
    d500 = per_gen_energy(R / "results_pld_kv_500tok_gated.csv", log)
    arms = ["pld-recent", "pld-gated-n2", "pld-gated-n3", "pld-gated-a1", "token-ngram-gated"]
    cols = [("100", d100, "general_text"), ("100", d100, "medical"), ("100", d100, "legal"),
            ("500", d500, "general_text"), ("500", d500, "legal")]
    rows = []
    plain = " & ".join(f"{d[(d.task == t) & (d.strategy == 'plain')].Jtok.mean():.1f}" for _, d, t in cols)
    rows.append(f"Plain decoding & -- & {plain} \\\\")
    abst = {}
    for a in arms:
        cells = []
        for _, d, t in cols:
            b = d[(d.task == t) & (d.strategy == a)].set_index("prompt_id")
            ref = d[(d.task == t) & (d.strategy == "token-ngram-gated")].set_index("prompt_id")
            diff = (b.Jtok - ref.Jtok.reindex(b.index)).values
            lo, hi = ci(diff)
            mark = "" if a == "token-ngram-gated" else ("" if lo <= 0 <= hi else "$^*$")
            cells.append(f"{b.Jtok.mean():.1f}{mark}")
            abst.setdefault(a, []).append(100 * (b.draft_empty / b.draft_calls).mean())
        rows.append(f"{ARM[a]} & {np.mean(abst[a]):.0f} & " + " & ".join(cells) + r" \\")
    body = "\n".join(rows)
    return rf"""\begin{{table*}}[t]
\centering
\small
\begin{{tabular}}{{lrrrrrr}}
\toprule
 & & \multicolumn{{3}}{{c}}{{100 tokens, $k=5$}} & \multicolumn{{2}}{{c}}{{500 tokens, $k=5$}} \\
\cmidrule(lr){{3-5}} \cmidrule(lr){{6-7}}
Drafter & Abstain \% & General & Medical & Legal & General & Legal \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\caption{{Energy in joules per 100 generated tokens (CPU+GPU+ANE power integrated over
each generation; mean over prompts). \emph{{Abstain}} is the mean share of draft calls
that proposed nothing. $^*$: paired difference from gated session memory has a 95\%
bootstrap interval excluding zero. A 3-token order floor on lookup comes within 1\,J of gated
session memory in every column.}}
\label{{tab:energy}}
\end{{table*}}"""


def table_agree() -> str:
    refs = {json.loads(l)["prompt_id"]: json.loads(l) for l in (R / "token_agreement_refs.jsonl").read_text().splitlines()}
    gens = [json.loads(l) for l in (R / "results_pld_kv.ids.jsonl").read_text().splitlines()]
    gens = [g for g in gens if "ids" in g]
    def same(g): return g["ids"] == refs[g["prompt_id"]]["plain_ids"][:len(g["ids"])]
    rows = []
    for label, key, vals in (("Domain", "task", list(TASK)), ("Drafter", "strategy", ["pld-earliest", "pld-recent", "token-ngram"]), ("$k$", "k", [3, 5, 8])):
        for v in vals:
            gg = [g for g in gens if g[key] == v]
            n = sum(same(g) for g in gg)
            name = TASK.get(v, ARM.get(v, str(v)))
            rows.append(f"{label} & {name} & {n}/{len(gg)} & {100*n/len(gg):.1f} \\\\")
        rows.append(r"\midrule")
    rows.pop()
    m = json.load(open(R / "token_agreement_margins.json"))["summary"]
    body = "\n".join(rows)
    return rf"""\begin{{table}}[t]
\centering
\small
\begin{{tabular}}{{llrr}}
\toprule
 & & Identical & \% \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\caption{{Exact token agreement between speculative output and greedy decoding
(2{{,}}700 100-token generations). The {m['n_divergence_points']} distinct divergence
points have a top-two logit margin of at most {m['divergence_margin_quantiles']['1.0']:.3f}
(median {m['divergence_margin_quantiles']['0.5']:.1f}) against a median of
{m['all_positions_margin_quantiles']['0.5']:.2f} over all generated positions; in
{m['spec_token_is_reference_runner_up']} of {m['n_divergence_points']} the speculative
token is the reference's runner-up.}}
\label{{tab:agree}}
\end{{table}}"""


def table_rep() -> str:
    log = R / "olifant_power_rep_20260923.txt"
    main = per_gen_energy(R / "results_pld_kv_500tok_rep12.csv", log)
    rerun = per_gen_energy(R / "results_pld_kv_500tok_rep12_rerun_general.csv", log)
    pen = pd.concat([main[main.task == "legal"], rerun])  # general text from the clean re-run
    greedy = pd.read_csv(R / "results_pld_kv_500tok.csv")
    greedy_gated = pd.read_csv(R / "results_pld_kv_500tok_gated.csv")
    arms = ["pld-earliest", "pld-recent", "pld-gated-n3", "token-ngram-gated"]
    rows = []
    cells = []
    for task in ("legal", "general_text"):
        p = pen[(pen.task == task) & (pen.strategy == "plain")]
        cells.append(f"1 & 1 & {p.Jtok.mean():.1f}")
    rows.append("Plain decoding & " + " & ".join(cells) + r" \\")
    for a in arms:
        cells = []
        for task in ("legal", "general_text"):
            g = greedy_gated if a == "pld-gated-n3" else greedy
            s_greedy = speedup(g, task, 5, a).mean()
            s_pen = speedup(pen, task, 5, a).mean()
            p = pen[(pen.task == task) & (pen.strategy == "plain")].set_index("prompt_id")
            b = pen[(pen.task == task) & (pen.strategy == a)].set_index("prompt_id")
            lo, hi = ci((b.Jtok - p.Jtok.reindex(b.index)).values)
            star = "$^*$" if hi < 0 else ""
            cells.append(f"{s_greedy:.2f} & {s_pen:.2f} & {b.Jtok.mean():.1f}{star}")
        rows.append(f"{ARM[a]} & " + " & ".join(cells) + r" \\")
    body = "\n".join(rows)
    return rf"""\begin{{table*}}[t]
\centering
\small
\begin{{tabular}}{{lrrrrrr}}
\toprule
 & \multicolumn{{3}}{{c}}{{Legal}} & \multicolumn{{3}}{{c}}{{General}} \\
\cmidrule(lr){{2-4}} \cmidrule(lr){{5-7}}
 & \multicolumn{{2}}{{c}}{{Speedup}} & J/100 & \multicolumn{{2}}{{c}}{{Speedup}} & J/100 \\
Drafter & greedy & penalised & penalised & greedy & penalised & penalised \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\caption{{500-token generations with a repetition penalty ($\theta$=1.2) on the verifier,
$k=5$, 30 prompts per domain, against greedy decoding. The penalty lowers the share of
positions in the last 100 tokens whose preceding 4-gram occurred earlier from 81\% to
28\% (legal) and from 84\% to 44\% (general). Energy in joules per 100 tokens;
$^*$: paired saving over plain decoding with a 95\% bootstrap interval excluding zero.}}
\label{{tab:rep}}
\end{{table*}}"""


def table_curve() -> str:
    rows = [json.loads(l) for l in (R / "results_pld_kv_500tok.ids.jsonl").read_text().splitlines()]
    arms = ["pld-earliest", "pld-recent", "token-ngram-gated"]
    out = []
    for task in ("legal", "general_text"):
        for a in arms:
            m = np.zeros((5, 2))  # accepted draft tokens, decoding steps
            for r in rows:
                if r["task"] == task and r["strategy"] == a and r.get("steps"):
                    for pos, _proposed, acc in r["steps"]:
                        m[min(pos // 100, 4)] += (acc, 1)
            vals = " & ".join(f"{m[b, 0] / m[b, 1]:.2f}" for b in range(5))
            out.append(f"{TASK[task]} & {ARM[a]} & {vals} \\\\")
        if task == "legal":
            out.append(r"\midrule")
    body = "\n".join(out)
    return rf"""\begin{{table}}[t]
\centering
\small
\setlength{{\tabcolsep}}{{3pt}}
\resizebox{{\columnwidth}}{{!}}{{%
\begin{{tabular}}{{llrrrrr}}
\toprule
 & & \multicolumn{{5}}{{c}}{{Generated tokens}} \\
\cmidrule(lr){{3-7}}
 & Drafter & 1--100 & --200 & --300 & --400 & --500 \\
\midrule
{body}
\bottomrule
\end{{tabular}}}}
\caption{{Accepted draft tokens per verifier step by position within 500-token greedy
generations ($k=5$, 30 prompts per domain). Drafting value rises as the output
accumulates, and the gap between most-recent and earliest-match lookup widens.}}
\label{{tab:curve}}
\end{{table}}"""


if __name__ == "__main__":
    outdir = ROOT / "docs" / "latex-arr" / "tables"
    outdir.mkdir(exist_ok=True)
    for name, fn in (("tab_pld", table_pld), ("tab_pld500", table_pld500),
                     ("tab_energy", table_energy), ("tab_agree", table_agree),
                     ("tab_rep", table_rep), ("tab_curve", table_curve)):
        out = outdir / f"{name}.tex"
        out.write_text("% Auto-generated by scripts/make_tables_arr.py\n" + fn() + "\n", encoding="utf-8")
        print("wrote", out)
