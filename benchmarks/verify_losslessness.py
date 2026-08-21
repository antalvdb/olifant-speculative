#!/usr/bin/env python3
"""
Verify that speculative decoding is lossless relative to plain greedy decoding.

Both modes use TrueSpeculativeDecoder with the same LocalVerifier and the same
direct logits.argmax() code path — the only difference is whether a draft model
is present. If losslessness holds, outputs must be byte-identical for every prompt.

Usage:
    python benchmarks/verify_losslessness.py \
        --draft-model models/olifant-eurlex \
        --task legal \
        --n-prompts 20 \
        --k 5
"""
from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from olifant_speculative.draft_models.olifant import OlifantDraftModel
from olifant_speculative.verifier_local import LocalVerifier
from olifant_speculative.decoder_true import TrueSpeculativeDecoder
from olifant_speculative.benchmark.datasets import (
    load_general_text_prompts,
    load_medical_prompts,
    load_legal_prompts,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logging.getLogger("transformers").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify losslessness of speculative decoding vs plain greedy"
    )
    parser.add_argument("--model", default="mistralai/Mistral-7B-v0.1")
    parser.add_argument("--draft-model", required=True,
                        help="Path to Olifant model directory")
    parser.add_argument("--task", choices=["general_text", "medical", "legal"],
                        default="legal")
    parser.add_argument("--n-prompts", type=int, default=20)
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--max-tokens", type=int, default=100)
    args = parser.parse_args()

    verifier = LocalVerifier(model_name=args.model)

    plain_decoder = TrueSpeculativeDecoder(draft_model=None, verifier=verifier, k=args.k)
    spec_decoder = TrueSpeculativeDecoder(
        draft_model=OlifantDraftModel(
            model_name=args.draft_model,
            tokenizer_name="mistralai/Mistral-7B-v0.1",
        ),
        verifier=verifier,
        k=args.k,
    )

    if args.task == "general_text":
        prompts = load_general_text_prompts(n=args.n_prompts)
    elif args.task == "medical":
        prompts = load_medical_prompts(n=args.n_prompts)
    else:
        prompts = load_legal_prompts(n=args.n_prompts)

    logger.info("Running losslessness check: %d prompts, k=%d, max_tokens=%d",
                len(prompts), args.k, args.max_tokens)

    n_match = 0
    mismatches = []

    for i, prompt in enumerate(prompts):
        plain_out = plain_decoder.generate(prompt.text, max_tokens=args.max_tokens)
        spec_out  = spec_decoder.generate(prompt.text,  max_tokens=args.max_tokens)

        match = plain_out.text == spec_out.text
        if match:
            n_match += 1
        else:
            mismatches.append((i, prompt.id, plain_out.text, spec_out.text))

        acc = (spec_out.n_draft_tokens_accepted / spec_out.n_draft_tokens_proposed
               if spec_out.n_draft_tokens_proposed else 0.0)
        status = "OK" if match else "MISMATCH"
        logger.info("Prompt %d (%s): %s  acc=%.1f%%",
                    i, prompt.id, status, acc * 100)

    print(f"\n{'='*60}")
    print(f"Losslessness: {n_match}/{len(prompts)} exact matches")
    if mismatches:
        print(f"\nMismatches ({len(mismatches)}):")
        for idx, pid, plain_text, spec_text in mismatches:
            # Find the character position where they first diverge.
            diverge = next(
                (i for i, (a, b) in enumerate(zip(plain_text, spec_text)) if a != b),
                min(len(plain_text), len(spec_text)),
            )
            print(f"\n--- Prompt {idx} (id={pid}), first divergence at char {diverge} ---")
            start = max(0, diverge - 40)
            print(f"  PLAIN[{start}:]: {plain_text[start:start+120]!r}")
            print(f"  SPEC [{start}:]: {spec_text[start:start+120]!r}")
    else:
        print("All outputs are byte-identical. Losslessness confirmed.")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
