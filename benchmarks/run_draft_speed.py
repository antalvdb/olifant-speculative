#!/usr/bin/env python3
"""
Draft model speed benchmark — raw next-token prediction throughput.

Measures how fast each draft model predicts a single next token given a
prompt, with no verifier involved. Useful for understanding the overhead
each draft model adds to a speculative decoding loop.

Usage:
    python benchmarks/run_draft_speed.py
    python benchmarks/run_draft_speed.py --n-prompts 20 --n-reps 3
"""
from __future__ import annotations

import argparse
import logging
import os
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from olifant_speculative.draft_models.ngram import NgramDraftModel
from olifant_speculative.draft_models.neural import NeuralDraftModel
from olifant_speculative.draft_models.olifant import OlifantDraftModel
from olifant_speculative.benchmark.datasets import load_general_text_prompts

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logging.getLogger("transformers").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def measure(model, prompts: list[str], n_reps: int) -> tuple[float, float]:
    """Return (mean_tps, std_tps) across all prompt × rep combinations."""
    times: list[float] = []
    for prompt in prompts:
        for _ in range(n_reps):
            t0 = time.perf_counter()
            tokens = model.draft(prompt, n_tokens=1)
            elapsed = time.perf_counter() - t0
            if tokens:
                times.append(1.0 / elapsed)
    if not times:
        return 0.0, 0.0
    mean = sum(times) / len(times)
    variance = sum((t - mean) ** 2 for t in times) / len(times)
    return mean, variance ** 0.5


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Raw draft model next-token prediction speed benchmark"
    )
    parser.add_argument("--n-prompts", type=int, default=10)
    parser.add_argument("--n-reps", type=int, default=5,
                        help="Repetitions per prompt (default: 5)")
    parser.add_argument("--olifant-fineweb-model", default="models/olifant-mistral")
    parser.add_argument("--olifant-wikitext-model", default="models/olifant-wikitext")
    parser.add_argument("--olifant-pubmed-model", default=None)
    parser.add_argument("--olifant-eurlex-model", default=None)
    parser.add_argument("--olifant-tokenizer", default="mistralai/Mistral-7B-v0.1")
    args = parser.parse_args()

    logger.info("Loading %d prompts…", args.n_prompts)
    prompts = [p.text for p in load_general_text_prompts(n=args.n_prompts)]

    models: dict[str, object] = {}
    models["ngram"] = NgramDraftModel(n=4)
    models["olifant-fineweb"] = OlifantDraftModel(
        model_name=args.olifant_fineweb_model,
        tokenizer_name=args.olifant_tokenizer,
    )
    models["olifant-wikitext"] = OlifantDraftModel(
        model_name=args.olifant_wikitext_model,
        tokenizer_name=args.olifant_tokenizer,
    )
    if args.olifant_pubmed_model:
        models["olifant-pubmed"] = OlifantDraftModel(
            model_name=args.olifant_pubmed_model,
            tokenizer_name=args.olifant_tokenizer,
        )
    if args.olifant_eurlex_model:
        models["olifant-eurlex"] = OlifantDraftModel(
            model_name=args.olifant_eurlex_model,
            tokenizer_name=args.olifant_tokenizer,
        )
    # Neural last — loads TinyLlama (~2.2 GB), keep separate from olifant memory
    models["neural"] = NeuralDraftModel()

    print(f"\n{'Model':<20} {'tok/s':>10} {'±':>8}  {'ms/tok':>8}")
    print("-" * 52)
    for name, model in models.items():
        logger.info("Benchmarking %s…", name)
        tps, std = measure(model, prompts, args.n_reps)
        ms = 1000.0 / tps if tps > 0 else float("inf")
        ms_std = 1000.0 * std / (tps ** 2) if tps > 0 else 0.0
        print(f"{name:<20} {tps:>10.1f} {std:>8.1f}  {ms:>8.2f} ms")
        if hasattr(model, "close"):
            model.close()

    print()


if __name__ == "__main__":
    main()
