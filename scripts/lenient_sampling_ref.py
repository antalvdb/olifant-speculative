"""Reference for lenient decoding: the verifier's own sampled outputs.

Lenient acceptance leaves the greedy path, but so does ordinary sampling, which
nobody counts as an error. This samples Qwen2.5-7B-Instruct on the same prompts
as lenient_live.py (temperature T, no top-k/top-p, several seeds) and scores the
outputs with the same measures: word similarity to plain greedy, mean
log-probability under the untempered verifier, similarity to the clean source
for the correction tasks, plus the share of tokens that are not the verifier's
top-1 (comparable to lenient_live's lenient accepts).

    python scripts/lenient_sampling_ref.py [--n 10] [--temps 0.7 1.0] [--seeds 0 1 2]

Output: results/edge_study/lenient_sampling_ref.jsonl, rows shaped like
lenient_live.jsonl (drafter "none", rule "sample-T<T>-s<seed>"); resumable.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lenient_live as L  # noqa: E402

OUT = L.STUDY / "lenient_sampling_ref.jsonl"


def sample(ver, prompt, temp, seed):
    torch = ver.torch
    ids = ver.chat_ids(prompt["user"])
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    with torch.no_grad():
        g = ver.model.generate(torch.tensor([ids], device="mps"), do_sample=True,
                               temperature=temp, top_k=0, top_p=1.0,
                               max_new_tokens=L.MAX_TOKENS, output_logits=True,
                               return_dict_in_generate=True, pad_token_id=ver.tok.eos_token_id)
    wall = time.perf_counter() - t0
    out = g.sequences[0, len(ids):].tolist()
    lps, nontop = [], 0
    for tok, lg in zip(out, g.logits):
        lp = torch.log_softmax(lg[0].float(), -1)
        lps.append(float(lp[tok]))
        nontop += int(lp.argmax()) != tok
    eos_at = next((i for i, t in enumerate(out) if t in ver.eos), None)
    if eos_at is not None:
        out, lps = out[: eos_at + 1], lps[: eos_at + 1]
    ver.release()
    return {"tokens": out, "n_tokens": len(out), "wall": wall, "tps": len(out) / wall,
            "lenient_accepts": nontop, "mean_logprob": sum(lps) / len(lps)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10, help="prompts per task")
    ap.add_argument("--temps", nargs="+", type=float, default=[0.7, 1.0])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    args = ap.parse_args()

    prompts = L.load_prompts(args.n)
    clean = L.clean_sources()
    done = set()
    if OUT.exists():
        done = {(r["task"], r["prompt_id"], r["rule"]) for r in map(json.loads, OUT.open())}
    ver = L.Verifier()
    todo = [(p, t, s) for t in args.temps for s in args.seeds for p in prompts
            if (p["task"], p["prompt_id"], f"sample-T{t}-s{s}") not in done]
    print(f"{len(todo)} runs", flush=True)
    for p, t, s in todo:
        res = sample(ver, p, t, s)
        text = ver.tok.decode(res["tokens"], skip_special_tokens=True)
        greedy_text = ver.tok.decode(p["greedy"], skip_special_tokens=True)
        row = {"task": p["task"], "prompt_id": p["prompt_id"], "drafter": "none",
               "rule": f"sample-T{t}-s{s}", **res, "text": text,
               "same_as_greedy": res["tokens"] == p["greedy"],
               "sim_greedy": L.word_sim(text, greedy_text)}
        if (p["task"], p["prompt_id"]) in clean:
            src = clean[(p["task"], p["prompt_id"])]
            row["sim_clean"] = L.word_sim(text, src)
            row["sim_clean_greedy"] = L.word_sim(greedy_text, src)
        with OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        print(f"  {p['task']:12s} {p['prompt_id']:18s} {row['rule']:16s} {res['n_tokens']:4d} tok "
              f"non-top1 {res['lenient_accepts']:3d} sim {row['sim_greedy']:.3f} "
              f"lp {res['mean_logprob']:.3f}", flush=True)


if __name__ == "__main__":
    main()
