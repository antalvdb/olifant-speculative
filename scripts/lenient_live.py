"""Live lenient speculative decoding: speed against quality.

The teacher-forced pass (lenient_teacher_forced.py) gave per-token acceptance
rates along the verifier's greedy path. Here the verifier really decodes under
each acceptance rule, so a lenient acceptance changes the context and
everything after it. Verifier Qwen2.5-7B-Instruct fp16 on MPS, single pass over
pending + draft per round (as edge_verifier_server.py), in-process: the network
cost of each round is known from step 1, so this measures tau and quality.

Acceptance of draft token x at a position whose verifier distribution is p:
  exact      x is the top-1 (lossless greedy, the papers' rule)
  typical    p(x) > min(0.09, 0.3 * exp(-H(p)))  (Medusa defaults)
  rank<=r    x is among the verifier's r most likely tokens, r in 2, 3, 5, 10
  ratio>=a   p(x) >= a * p(top-1): accept only near-ties (GUARDED_RULES)
  ...+norep  as the rule, but never accept a non-top-1 token that would repeat a
             4-gram of the generated text (against copy loops)
At the first rejected position the verifier's top-1 is emitted; after a fully
accepted draft, its top-1 at the last position (the bonus token).

Drafters: pld (prompt lookup, most recent match, k=8), olifant (IGTree of the
matched domain, k=4, its text re-tokenised for Qwen), pld+olifant (prompt lookup
when it has a match, Olifant otherwise).

Quality, per output: word-level similarity to the verifier's plain greedy output
(step 1 server-greedy), mean log-probability of the output under the verifier,
and for the correction tasks word-level similarity to the clean source text
(the typos were seeded into it, so this is the task score).

    python scripts/lenient_live.py [--n 10] [--rules ...] [--drafters ...]
    python scripts/lenient_live.py --summary
    python scripts/lenient_live.py --out lenient_live_clean.jsonl --drafters none ...
        (timing run on a quiet machine; drafter "none" never drafts, so "none"
        with "exact" is plain greedy decoding through the same code path)

Output: results/edge_study/lenient_live.jsonl, one row per (task, prompt,
drafter, rule); resumable.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from olifant_speculative.draft_models.prompt_lookup_ref import PromptLookupRefDraftModel  # noqa: E402

STUDY = ROOT / "results" / "edge_study"
OUT = STUDY / "lenient_live.jsonl"
GREEDY_RUNS = ["step1_hf-qwen7b.jsonl", "step1_hf-qwen7b-rerun.jsonl"]  # later wins
REFS = ROOT / "results" / "api_probe" / "stage2_refs_hetzner.jsonl"
MODEL = "Qwen/Qwen2.5-7B-Instruct"
TASKS = ["general_text", "legal", "rewrite", "correct_en", "correct_nl"]
OLIFANT_IBASE = {"general_text": "olifant-wikitext", "rewrite": "olifant-wikitext",
                 "legal": "olifant-eurlex", "correct_en": "olifant-wikitext",
                 "correct_nl": "olifant-dutch-wiki"}
RULES = ["exact", "typical", "rank<=2", "rank<=3", "rank<=5", "rank<=10"]
GUARDED_RULES = ["ratio>=0.5", "ratio>=0.5+norep", "rank<=10+norep"]
SWEEP_RULES = ["ratio>=0.3", "ratio>=0.2", "ratio>=0.1"]  # threshold sweep, pld+olifant only
DRAFTERS = ["pld", "olifant", "pld+olifant"]
K = {"pld": 8, "olifant": 4}
MAX_TOKENS = 300


def load_prompts(n):
    greedy = {}
    for name in GREEDY_RUNS:
        for line in (STUDY / name).open():
            r = json.loads(line)
            if r["condition"] == "server-greedy":
                greedy[(r["task"], r["prompt_id"])] = r["tokens"]
    rows = [json.loads(l) for l in REFS.open()]
    out = []
    for t in TASKS:
        for r in [x for x in rows if x["task"] == t][:n]:
            out.append({"task": t, "prompt_id": r["prompt_id"], "user": r["user"],
                        "greedy": greedy[(t, r["prompt_id"])]})
    return out


def clean_sources():
    """The correction tasks' texts before typo seeding, rebuilt with the stage 2
    generator (30 prompts per task) and checked against the stored prompts."""
    import api_references_stage2 as s2

    n = 30
    src_en = s2.load_general_text_prompts(n=3 * n, prefix_words=150)[2 * n:]
    out = {("correct_en", p.id): p.text for p in src_en}
    out.update({("correct_nl", pid): t for pid, t in s2.dutch_passages(n)})
    stored = {(r["task"], r["prompt_id"]): r["user"] for r in map(json.loads, REFS.open())}
    for i, p in enumerate(src_en):
        assert stored[("correct_en", p.id)] == s2.CORRECT["en"] + s2.add_typos(p.text, i)
    for i, (pid, t) in enumerate(s2.dutch_passages(n)):
        assert stored[("correct_nl", pid)] == s2.CORRECT["nl"] + s2.add_typos(t, i)
    return out


class Verifier:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(
            MODEL, dtype=torch.float16, device_map="mps").eval()
        eos = self.model.generation_config.eos_token_id
        self.eos = {self.tok.eos_token_id, *(eos if isinstance(eos, list) else [eos])} - {None}

    def chat_ids(self, user):
        out = self.tok.apply_chat_template([{"role": "user", "content": user}],
                                           add_generation_prompt=True)
        return list(out["input_ids"] if hasattr(out, "keys") else out)

    def logprobs(self, ids, cache):
        with self.torch.no_grad():
            x = self.torch.tensor([ids], device="mps")
            lg = self.model(x, past_key_values=cache, use_cache=True).logits[0].float()
        return self.torch.log_softmax(lg, -1)

    def release(self):
        import gc

        gc.collect()
        self.torch.mps.empty_cache()


def repeats(gen, x, n=4):
    """Whether the n-gram that x would end already occurs in the generated text."""
    if len(gen) < n:
        return False
    g = tuple(gen[-(n - 1):]) + (x,)
    return any(tuple(gen[i:i + n]) == g for i in range(len(gen) - n + 1))


def accept(rule, lp, x, gen=()):
    """lp: log-probabilities at one position (tensor); x: draft id; gen: tokens
    generated so far (for the +norep guard)."""
    if int(lp.argmax()) == x:
        return True
    rule, _, guard = rule.partition("+")
    if guard == "norep" and repeats(list(gen), x):
        return False
    if rule == "exact":
        return False
    if rule.startswith("ratio>="):
        return float(lp[x] - lp.max()) >= math.log(float(rule[7:]))
    if rule == "typical":
        p = lp.exp()
        ent = float(-(p * lp).sum())
        return math.exp(float(lp[x])) > min(0.09, 0.3 * math.exp(-ent))
    r = int(rule.split("<=")[1])
    return int((lp > lp[x]).sum()) < r


class OlifantDrafter:
    """Olifant's next-k text for the current context, as Qwen token ids."""

    def __init__(self, ibase, qtok):
        from olifant_speculative.draft_models.olifant import OlifantDraftModel

        self.model = OlifantDraftModel(str(ROOT / "models" / ibase), with_distributions=False)
        self.qtok = qtok
        self.model._draft_local("The", 1)  # start timblserver (about a minute) outside the timing

    def draft(self, user, gen_ids, k):
        text = self.qtok.decode(gen_ids)
        pieces = self.model._draft_local((user + "\n" + text)[-120:], k)
        d = "".join(p.text for p in pieces)
        return self.qtok.encode(d, add_special_tokens=False)[:k] if d else []

    def close(self):
        self.model.close()


def decode(ver, prompt, drafter, rule, oli):
    torch = ver.torch
    from transformers import DynamicCache

    ids = ver.chat_ids(prompt["user"])
    n_prompt = len(ids)
    pld = PromptLookupRefDraftModel(3, "recent") if "pld" in drafter else None
    t0 = time.perf_counter()
    cache = DynamicCache()
    lp = ver.logprobs(ids, cache)[-1]
    pending = int(lp.argmax())
    out, out_lp = [pending], [float(lp[pending])]
    passes = proposed = accepted = lenient = 0
    src = defaultdict(int)  # drafted tokens accepted, by drafter
    while len(out) < MAX_TOKENS and pending not in ver.eos:
        room = MAX_TOKENS - len(out)
        draft, who = [], None
        if pld:
            draft, who = pld.draft_ids(ids + out, min(K["pld"], room)), "pld"
        if not draft and oli is not None and "olifant" in drafter:
            draft, who = oli.draft(prompt["user"], out, min(K["olifant"], room)), "olifant"
        n = cache.get_seq_length()
        lps = ver.logprobs([pending] + draft, cache)
        passes += 1
        proposed += len(draft)
        new, new_lp = [], []
        for j, x in enumerate(draft):
            if not accept(rule, lps[j], x, out + new):
                cache.crop(n + 1 + j)
                nxt = int(lps[j].argmax())
                new_lp_next = float(lps[j][nxt])
                break
            new.append(x)
            new_lp.append(float(lps[j][x]))
            lenient += int(lps[j].argmax()) != x
        else:
            nxt = int(lps[len(draft)].argmax())
            new_lp_next = float(lps[len(draft)][nxt])
        accepted += len(new)
        if who:
            src[who] += len(new)
        eos_at = next((i for i, t in enumerate(new) if t in ver.eos), None)
        if eos_at is not None:
            out += new[: eos_at + 1]
            out_lp += new_lp[: eos_at + 1]
            break
        out += new + [nxt]
        out_lp += new_lp + [new_lp_next]
        pending = nxt
    wall = time.perf_counter() - t0
    del cache
    ver.release()
    out, out_lp = out[:MAX_TOKENS], out_lp[:MAX_TOKENS]
    return {"tokens": out, "n_tokens": len(out), "wall": wall, "tps": len(out) / wall,
            "passes": passes, "tau": len(out) / max(passes, 1), "proposed": proposed,
            "accepted": accepted, "lenient_accepts": lenient, "accepted_by": dict(src),
            "mean_logprob": sum(out_lp) / len(out_lp), "n_prompt": n_prompt}


def word_sim(a, b):
    from difflib import SequenceMatcher

    return SequenceMatcher(None, a.split(), b.split(), autojunk=False).ratio()


def summary():
    rows = [json.loads(l) for l in OUT.open()]
    agg = defaultdict(lambda: defaultdict(float))
    for r in rows:
        a = agg[(r["task"], r["drafter"], r["rule"])]
        a["n"] += 1
        a["tok"] += r["n_tokens"]
        a["wall"] += r["wall"]
        a["passes"] += r["passes"]
        a["lenient"] += r["lenient_accepts"]
        a["same"] += r["same_as_greedy"]
        for k in ("sim_greedy", "mean_logprob", "sim_clean"):
            a[k] += r.get(k, 0.0)
    print("tau = tokens per verifier pass; sim = word similarity to plain greedy; "
          "lp = mean log-prob under the verifier; clean = similarity to the clean "
          "source (correction tasks)")
    for t in TASKS:
        keys = [(d, ru) for d in DRAFTERS + ["none"] for ru in RULES + GUARDED_RULES + SWEEP_RULES if (t, d, ru) in agg]
        if not keys:
            continue
        # Greedy's own similarity to the clean source, once per prompt.
        gc = {r["prompt_id"]: r["sim_clean_greedy"] for r in rows if r["task"] == t and "sim_clean_greedy" in r}
        g = sum(gc.values()) / len(gc) if gc else None
        print(f"\n== {t} ==" + (f"  greedy clean {g:.3f}" if gc else ""))
        print(f"{'drafter':12s} {'rule':9s} {'n':>3s} {'tau':>6s} {'tok/s':>6s} {'lenient%':>8s} "
              f"{'same':>5s} {'sim':>6s} {'lp':>7s}" + (f" {'clean':>6s}" if g is not None else ""))
        for d, ru in keys:
            a = agg[(t, d, ru)]
            n = a["n"]
            print(f"{d:12s} {ru:9s} {int(n):3d} {a['tok'] / a['passes']:6.2f} {a['tok'] / a['wall']:6.1f} "
                  f"{100 * a['lenient'] / a['tok']:8.1f} {int(a['same']):5d} {a['sim_greedy'] / n:6.3f} "
                  f"{a['mean_logprob'] / n:7.3f}" + (f" {a['sim_clean'] / n:6.3f}" if g is not None else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--n", type=int, default=10, help="prompts per task")
    ap.add_argument("--rules", nargs="+", default=RULES)
    ap.add_argument("--drafters", nargs="+", default=DRAFTERS)
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--out", help="output file name in results/edge_study (default lenient_live.jsonl)")
    args = ap.parse_args()
    global OUT
    if args.out:
        OUT = STUDY / args.out
    if args.summary:
        return summary()

    prompts = [p for p in load_prompts(args.n) if p["task"] in args.tasks]
    clean = clean_sources()
    done = set()
    if OUT.exists():
        done = {(r["task"], r["prompt_id"], r["drafter"], r["rule"]) for r in map(json.loads, OUT.open())}
    ver = Verifier()
    # Warm-up so the first measured run is not penalised.
    decode(ver, {"user": "Hello", "greedy": []}, "pld", "exact", None)
    by_ibase = defaultdict(list)
    for p in prompts:
        by_ibase[OLIFANT_IBASE[p["task"]]].append(p)
    for ibase, ps in by_ibase.items():
        todo = [(p, d, r) for p in ps for d in args.drafters for r in args.rules
                if (p["task"], p["prompt_id"], d, r) not in done]
        print(f"{ibase}: {len(todo)} runs", flush=True)
        if not todo:
            continue
        oli = OlifantDrafter(ibase, ver.tok) if any("olifant" in d for _, d, _ in todo) else None
        for p, d, r in todo:
            res = decode(ver, p, d, r, oli)
            text = ver.tok.decode(res["tokens"], skip_special_tokens=True)
            greedy_text = ver.tok.decode(p["greedy"], skip_special_tokens=True)
            row = {"task": p["task"], "prompt_id": p["prompt_id"], "drafter": d, "rule": r,
                   **res, "text": text, "same_as_greedy": res["tokens"] == p["greedy"],
                   "sim_greedy": word_sim(text, greedy_text)}
            if (p["task"], p["prompt_id"]) in clean:
                src = clean[(p["task"], p["prompt_id"])]
                row["sim_clean"] = word_sim(text, src)
                row["sim_clean_greedy"] = word_sim(greedy_text, src)
            with OUT.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(f"  {p['task']:12s} {p['prompt_id']:18s} {d:12s} {r:9s} "
                  f"tau {res['tau']:5.2f} {res['tps']:5.1f} tok/s lenient {res['lenient_accepts']:3d} "
                  f"sim {row['sim_greedy']:.3f} lp {res['mean_logprob']:.3f}", flush=True)
        if oli:
            oli.close()


if __name__ == "__main__":
    main()
