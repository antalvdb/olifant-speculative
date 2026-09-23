"""Job B, phase 2: are divergences numerical near-ties?

For every prompt, teacher-forces the harness's plain greedy continuation through
the float16 verifier in one pass and records the top-1 minus top-2 logit margin
at each generated position. For each divergence point found by
scripts/analyze_token_agreement.py (--divergent-out), reports the margin at that
position and whether the speculative path's token was the reference's runner-up.
If divergences are float16 tie-breaks, they sit at near-zero margins while
typical positions have margins orders of magnitude larger.

(A float32 re-run is not possible on this 32 GB machine: the weights alone need ~29 GB.)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch

from olifant_speculative.benchmark.datasets import (
    load_general_text_prompts,
    load_legal_prompts,
    load_medical_prompts,
)
from olifant_speculative.verifier_local_kv import KVLocalVerifier

ROOT = Path(__file__).resolve().parent.parent


def main() -> None:
    cases = json.loads((ROOT / "results" / "token_agreement_divergences.json").read_text())
    refs = {}
    for line in (ROOT / "results" / "token_agreement_refs.jsonl").read_text().splitlines():
        r = json.loads(line)
        refs[r["prompt_id"]] = r
    prompts = {p.id: p for p in load_general_text_prompts(n=100) + load_medical_prompts(n=100)
               + load_legal_prompts(n=100)}

    verifier = KVLocalVerifier(model_name="mistralai/Mistral-7B-v0.1", torch_dtype=torch.float16)
    tok = verifier.tokenizer
    margins = {}
    all_margins: list[float] = []
    for pid, ref in refs.items():
        prompt_ids = tok.encode(prompts[pid].text, add_special_tokens=True)
        ids = torch.tensor([prompt_ids + ref["plain_ids"]], device=verifier.device)
        with torch.no_grad():
            logits = verifier._model(ids).logits[0].float()
        gen = logits[len(prompt_ids) - 1: len(prompt_ids) - 1 + len(ref["plain_ids"])]
        top = gen.topk(2, dim=-1)
        m = (top.values[:, 0] - top.values[:, 1]).tolist()
        margins[pid] = {"margin": m, "top2": top.indices.tolist()}
        all_margins += m

    out = []
    for c in cases:
        mg = margins[c["prompt_id"]]
        pos = c["pos"]
        out.append({**c, "margin": mg["margin"][pos], "ref_top2": mg["top2"][pos],
                    "spec_is_runner_up": c["spec_token"] in mg["top2"][pos]})
    t = torch.tensor(all_margins)
    d = torch.tensor([o["margin"] for o in out])
    summary = {
        "n_positions": len(all_margins), "n_divergence_points": len(out),
        "all_positions_margin_quantiles": {q: float(t.quantile(q)) for q in (0.01, 0.05, 0.25, 0.5, 0.75)},
        "divergence_margin_quantiles": {q: float(d.quantile(q)) for q in (0.0, 0.25, 0.5, 0.75, 1.0)},
        "share_of_all_positions_below_max_divergence_margin": float((t <= d.max()).float().mean()),
        "spec_token_is_reference_runner_up": sum(o["spec_is_runner_up"] for o in out),
    }
    (ROOT / "results" / "token_agreement_margins.json").write_text(
        json.dumps({"summary": summary, "cases": out}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
