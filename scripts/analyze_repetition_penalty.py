"""Text statistics for greedy vs repetition-penalised 500-token generations.

Compares the verifier's output under plain greedy decoding (the 500-token
comparison) with its output under the CTRL repetition penalty (theta=1.2):
generated length, the share of positions whose preceding 4-gram already
occurred earlier in the generation (by 100-token bin), distinct-2, and, with
--ppl, the perplexity of each output under the unpenalised verifier.

Greedy outputs are taken from the most-recent lookup arm, which is
token-identical to greedy decoding up to float16 ties (Section 6); penalised
outputs from plain penalised decoding.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
R = ROOT / "results"


def load(path: Path, strategy: str, tasks: set[str]) -> dict[tuple[str, str], list[int]]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        g = json.loads(line)
        if g["strategy"] == strategy and g["task"] in tasks and "ids" in g:
            out[(g["task"], g["prompt_id"])] = g["ids"]
    return out


def repeated_context(ids: list[int], n: int = 4) -> np.ndarray:
    """1 where the n-gram ending just before position i occurred earlier."""
    seen, flags = set(), np.zeros(len(ids))
    for i in range(n, len(ids)):
        ctx = tuple(ids[i - n:i])
        flags[i] = ctx in seen
        seen.add(ctx)
    return flags


def distinct2(ids: list[int]) -> float:
    grams = list(zip(ids, ids[1:]))
    return len(set(grams)) / max(len(grams), 1)


def main() -> None:
    greedy = load(R / "results_pld_kv_500tok.ids.jsonl", "pld-recent", {"legal", "general_text"})
    pen = load(R / "results_pld_kv_500tok_rep12.ids.jsonl", "plain", {"legal"})
    rerun = R / "results_pld_kv_500tok_rep12_rerun_general.ids.jsonl"
    src = rerun if rerun.exists() else R / "results_pld_kv_500tok_rep12.ids.jsonl"
    pen.update(load(src, "plain", {"general_text"}))

    for task in ("legal", "general_text"):
        G = [v for (t, _), v in greedy.items() if t == task]
        P = [v for (t, _), v in pen.items() if t == task]
        print(f"\n== {task}: {len(G)} greedy, {len(P)} penalised outputs")
        for name, S in (("greedy", G), ("penalised", P)):
            lens = np.array([len(s) for s in S])
            bins = []
            for b in range(5):
                vals = [repeated_context(s)[b * 100:(b + 1) * 100].mean() for s in S if len(s) > b * 100 + 4]
                bins.append(f"{100 * np.mean(vals):4.0f}" if vals else "   -")
            print(f"  {name:9} length mean {lens.mean():5.0f} (min {lens.min()}, <500: {(lens < 500).sum()})"
                  f" | repeated 4-gram contexts by 100-token bin (%): {' '.join(bins)}"
                  f" | distinct-2 {np.mean([distinct2(s) for s in S]):.3f}")

    if "--ppl" in sys.argv:
        import torch
        sys.path.insert(0, str(ROOT / "src"))
        from olifant_speculative.benchmark.datasets import load_general_text_prompts, load_legal_prompts
        from olifant_speculative.verifier_local_kv import KVLocalVerifier
        v = KVLocalVerifier(torch_dtype=torch.float16)
        text = {p.id: p.text for p in load_legal_prompts(n=30) + load_general_text_prompts(n=30)}
        print("\nPerplexity of the generated tokens under the unpenalised verifier:")
        for task in ("legal", "general_text"):
            for name, D in (("greedy", greedy), ("penalised", pen)):
                nll = []
                for (t, pid), ids in D.items():
                    if t != task:
                        continue
                    prompt = v.tokenizer.encode(text[pid], add_special_tokens=True)
                    x = torch.tensor([prompt + ids], device=v.device)
                    with torch.no_grad():
                        logits = v._model(x).logits[0, len(prompt) - 1:-1].float()
                    lp = torch.log_softmax(logits, -1).gather(1, torch.tensor(ids, device=v.device)[:, None])
                    nll.append(-lp.mean().item())
                print(f"  {task:12} {name:9} perplexity {np.exp(np.mean(nll)):.2f}")


if __name__ == "__main__":
    main()
