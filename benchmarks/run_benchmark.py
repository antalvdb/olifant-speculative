#!/usr/bin/env python3
"""
Olifant speculative decoding benchmark — CLI entry point.

Usage:
    python benchmarks/run_benchmark.py --help
    python benchmarks/run_benchmark.py --model mistral --k 3 5 8 --n-prompts 10
"""
from __future__ import annotations

import argparse
import logging
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import sys
from pathlib import Path

# Allow running from repo root without installing.
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from olifant_speculative.draft_models.olifant import OlifantDraftModel
from olifant_speculative.draft_models.ngram import NgramDraftModel
from olifant_speculative.draft_models.neural import NeuralDraftModel
from olifant_speculative.verifier import OllamaVerifier
from olifant_speculative.decoder import SpeculativeDecoder
from olifant_speculative.benchmark.runner import BenchmarkRunner
from olifant_speculative.benchmark.datasets import (
    load_general_text_prompts,
    load_code_prompts,
    load_medical_prompts,
    load_legal_prompts,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("absl").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def build_strategies(
    verifier: OllamaVerifier,
    olifant_fineweb_model: str,
    olifant_wikitext_model: str,
    olifant_tokenizer: str,
    olifant_memorized_model: str | None = None,
    olifant_pubmed_model: str | None = None,
    olifant_eurlex_model: str | None = None,
) -> dict[str, SpeculativeDecoder]:
    strategies = {
        "plain": SpeculativeDecoder(draft_model=None, verifier=verifier),
        "ngram": SpeculativeDecoder(draft_model=NgramDraftModel(n=4), verifier=verifier),
        "neural": SpeculativeDecoder(draft_model=NeuralDraftModel(), verifier=verifier),
        "olifant-fineweb": SpeculativeDecoder(
            draft_model=OlifantDraftModel(
                model_name=olifant_fineweb_model,
                tokenizer_name=olifant_tokenizer,
            ),
            verifier=verifier,
        ),
        "olifant-wikitext": SpeculativeDecoder(
            draft_model=OlifantDraftModel(
                model_name=olifant_wikitext_model,
                tokenizer_name=olifant_tokenizer,
            ),
            verifier=verifier,
        ),
    }
    if olifant_memorized_model:
        strategies["olifant-memorized"] = SpeculativeDecoder(
            draft_model=OlifantDraftModel(
                model_name=olifant_memorized_model,
                tokenizer_name=olifant_tokenizer,
            ),
            verifier=verifier,
        )
    if olifant_pubmed_model:
        strategies["olifant-pubmed"] = SpeculativeDecoder(
            draft_model=OlifantDraftModel(
                model_name=olifant_pubmed_model,
                tokenizer_name=olifant_tokenizer,
            ),
            verifier=verifier,
        )
    if olifant_eurlex_model:
        strategies["olifant-eurlex"] = SpeculativeDecoder(
            draft_model=OlifantDraftModel(
                model_name=olifant_eurlex_model,
                tokenizer_name=olifant_tokenizer,
            ),
            verifier=verifier,
        )
    return strategies


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Olifant speculative decoding benchmark"
    )
    parser.add_argument("--model", default="mistral", help="Ollama model name")
    parser.add_argument(
        "--host", default="http://localhost:11434", help="Ollama host URL"
    )
    parser.add_argument(
        "--k", nargs="+", type=int, default=[3, 5, 8],
        help="Draft lengths to sweep (default: 3 5 8)"
    )
    parser.add_argument(
        "--n-prompts", type=int, default=100,
        help="Number of WikiText-103 prompts (default: 100)"
    )
    parser.add_argument(
        "--max-tokens", type=int, default=200,
        help="Tokens to generate per prompt (default: 200)"
    )
    parser.add_argument(
        "--tasks", nargs="+", default=["general_text", "code"],
        choices=["general_text", "code", "medical", "legal"],
    )
    parser.add_argument(
        "--output", default="results/results.csv",
        help="Output CSV path (default: results/results.csv)"
    )
    parser.add_argument(
        "--olifant-fineweb-model", default="models/olifant-mistral",
        help="Olifant FineWeb-edu model directory (default: models/olifant-mistral)"
    )
    parser.add_argument(
        "--olifant-wikitext-model", default="models/olifant-wikitext",
        help="Olifant WikiText-103 model directory (default: models/olifant-wikitext)"
    )
    parser.add_argument(
        "--olifant-tokenizer", default="mistralai/Mistral-7B-v0.1",
        help="Tokenizer for Olifant (default: mistralai/Mistral-7B-v0.1)"
    )
    parser.add_argument(
        "--olifant-memorized-model", default=None,
        help="Olifant model trained on the test split (memorisation upper-bound; omit to skip)"
    )
    parser.add_argument(
        "--olifant-pubmed-model", default=None,
        help="Olifant model trained on PubMed (medical domain; omit to skip)"
    )
    parser.add_argument(
        "--olifant-eurlex-model", default=None,
        help="Olifant model trained on EurLex (legal domain; omit to skip)"
    )
    parser.add_argument(
        "--n-medical-prompts", type=int, default=100,
        help="Number of PubMed prompts for medical task (default: 100)"
    )
    parser.add_argument(
        "--n-legal-prompts", type=int, default=100,
        help="Number of EurLex prompts for legal task (default: 100)"
    )
    parser.add_argument(
        "--strategies", nargs="+", default=None,
        help="Subset of strategies to run (default: all). "
             "Choices: plain ngram neural olifant-fineweb olifant-wikitext olifant-memorized olifant-pubmed olifant-eurlex"
    )
    args = parser.parse_args()

    logger.info("Connecting to Ollama at %s (model: %s)", args.host, args.model)
    verifier = OllamaVerifier(model=args.model, host=args.host)

    # ── Load prompts ──────────────────────────────────────────────────────────
    prompts = []
    if "general_text" in args.tasks:
        logger.info("Loading %d WikiText-103 prompts...", args.n_prompts)
        prompts += load_general_text_prompts(n=args.n_prompts)

    if "code" in args.tasks:
        logger.info("Loading HumanEval prompts...")
        prompts += load_code_prompts()

    if "medical" in args.tasks:
        logger.info("Loading %d PubMed prompts...", args.n_medical_prompts)
        prompts += load_medical_prompts(n=args.n_medical_prompts)

    if "legal" in args.tasks:
        logger.info("Loading %d EurLex prompts...", args.n_legal_prompts)
        prompts += load_legal_prompts(n=args.n_legal_prompts)

    logger.info("Total prompts: %d", len(prompts))

    # ── Generate plain-Ollama references for ROUGE-L ─────────────────────────
    logger.info("Generating plain Ollama references for ROUGE-L scoring...")
    for prompt in prompts:
        if prompt.task in ("general_text", "medical", "legal"):
            ref_out = verifier.generate(prompt.text, num_predict=args.max_tokens)
            prompt.reference = "".join(t.text for t in ref_out.tokens)

    # ── Build strategies ─────────────────────────────────────────────────────
    logger.info(
        "Loading draft models (fineweb: %s, wikitext: %s)...",
        args.olifant_fineweb_model, args.olifant_wikitext_model,
    )
    strategies = build_strategies(
        verifier,
        args.olifant_fineweb_model,
        args.olifant_wikitext_model,
        args.olifant_tokenizer,
        args.olifant_memorized_model,
        args.olifant_pubmed_model,
        args.olifant_eurlex_model,
    )
    if args.strategies:
        unknown = set(args.strategies) - set(strategies)
        if unknown:
            logger.error("Unknown strategies: %s. Available: %s", unknown, list(strategies))
            sys.exit(1)
        strategies = {k: v for k, v in strategies.items() if k in args.strategies}

    # ── Run ───────────────────────────────────────────────────────────────────
    total_runs = len(strategies) * len(args.k) * len(prompts)
    logger.info(
        "Running: %d strategies × %d K values × %d prompts = %d total generations",
        len(strategies), len(args.k), len(prompts), total_runs,
    )

    runner = BenchmarkRunner(
        strategies=strategies,
        k_values=args.k,
        output_path=args.output,
    )
    results = runner.run(prompts, max_tokens=args.max_tokens)

    logger.info("Done. %d results written to %s", len(results), args.output)


if __name__ == "__main__":
    main()
