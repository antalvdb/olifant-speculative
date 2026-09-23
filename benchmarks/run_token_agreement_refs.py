"""Job B, phase 1: greedy reference token ids for exact-agreement analysis.

For every benchmark prompt, saves two non-speculative greedy continuations:

    hf_ids     model.generate(), called exactly as KVLocalVerifier.generate()
               (the "independent greedy reference" behind the paper's ROUGE-L)
    plain_ids  the KVSpeculativeDecoder loop with a drafter that never proposes,
               i.e. the harness's own one-token-per-pass path

Speculative outputs (results/results_pld_kv.ids.jsonl) are compared against
both by scripts/analyze_token_agreement.py. Resumable by prompt id.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch

from olifant_speculative.benchmark.datasets import (
    load_general_text_prompts,
    load_legal_prompts,
    load_medical_prompts,
)
from olifant_speculative.decoder_kv import KVSpeculativeDecoder
from olifant_speculative.verifier_local_kv import KVLocalVerifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("transformers").setLevel(logging.ERROR)
logger = logging.getLogger(__name__)


class NullDrafter:
    """Never proposes; keeps the decoder's running id list (mutated in place)."""

    name = "null"
    context_ids: list[int] | None = None

    def draft_ids(self, context_ids: list[int], k: int) -> list[int]:
        self.context_ids = context_ids
        return []


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=100)
    ap.add_argument("--output", default="results/token_agreement_refs.jsonl")
    args = ap.parse_args()

    out = Path(args.output)
    done = set()
    if out.exists():
        done = {json.loads(l)["prompt_id"] for l in out.read_text(encoding="utf-8").splitlines() if l}

    verifier = KVLocalVerifier(model_name="mistralai/Mistral-7B-v0.1", torch_dtype=torch.float16)
    tok = verifier.tokenizer
    null = NullDrafter()
    decoder = KVSpeculativeDecoder(draft_model=null, verifier=verifier, k=5)

    prompts = (load_general_text_prompts(n=args.n_prompts)
               + load_medical_prompts(n=args.n_prompts)
               + load_legal_prompts(n=args.n_prompts))
    with open(out, "a", encoding="utf-8") as fh:
        for i, prompt in enumerate(prompts):
            if prompt.id in done:
                continue
            inputs = tok(prompt.text, return_tensors="pt").to(verifier.device)
            n_prompt = inputs["input_ids"].shape[1]
            with torch.no_grad():
                output_ids = verifier._model.generate(
                    **inputs, max_new_tokens=args.max_tokens, do_sample=False,
                    temperature=1.0, pad_token_id=tok.eos_token_id,
                )
            hf_ids = output_ids[0, n_prompt:].tolist()

            null.context_ids = None
            decoder.generate(prompt.text, max_tokens=args.max_tokens)
            plain_ids = null.context_ids[n_prompt:n_prompt + args.max_tokens]

            fh.write(json.dumps({"prompt_id": prompt.id, "task": prompt.task,
                                 "n_prompt": n_prompt, "hf_ids": hf_ids,
                                 "plain_ids": plain_ids}) + "\n")
            fh.flush()
            if i % 25 == 0:
                logger.info("%d/%d  hf==plain: %s", i, len(prompts), hf_ids == plain_ids)
    logger.info("Done: %s", out)


if __name__ == "__main__":
    main()
