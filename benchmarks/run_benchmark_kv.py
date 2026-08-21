#!/usr/bin/env python3
"""
Olifant KV-cache speculative decoding benchmark.

Uses a local transformers verifier with a persistent KV cache so each
forward pass covers only the new draft tokens, not the full context.
Results are directly comparable to run_benchmark_true.py (no-KV-cache).

Usage:
    conda run -n ml3.12 --no-capture-output python benchmarks/run_benchmark_kv.py \\
        --model mistralai/Mistral-7B-v0.1 \\
        --tasks general_text medical legal \\
        --strategies plain olifant-fineweb olifant-pubmed olifant-eurlex \\
        --olifant-pubmed-model models/olifant-pubmed \\
        --olifant-eurlex-model models/olifant-eurlex \\
        --k 3 5 8 --n-prompts 20 --max-tokens 100 \\
        --output results/results_kv.csv
"""
from __future__ import annotations

import argparse
import json
import logging
import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from olifant_speculative.draft_models.olifant import OlifantDraftModel
from olifant_speculative.draft_models.ngram import NgramDraftModel
try:  # session-memory strategies (separate work in progress); optional
    from olifant_speculative.draft_models.session_ngram import (
        HybridDraftModel,
        TokenNgramDraftModel,
    )
except ImportError:
    HybridDraftModel = TokenNgramDraftModel = None
from olifant_speculative.verifier_local_kv import KVLocalVerifier
from olifant_speculative.decoder_kv import KVSpeculativeDecoder
from olifant_speculative.benchmark.runner import BenchmarkRunner
from olifant_speculative.benchmark.datasets import (
    load_general_text_prompts,
    load_medical_prompts,
    load_legal_prompts,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logging.getLogger("transformers").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def build_strategies(
    verifier: KVLocalVerifier,
    olifant_fineweb_model: str,
    olifant_wikitext_model: str,
    olifant_tokenizer: str,
    olifant_pubmed_model: str | None = None,
    olifant_eurlex_model: str | None = None,
    requested: set[str] | None = None,
    neural_device: str = "mps",
    hybrid_beta: float = 0.5,
) -> dict[str, KVSpeculativeDecoder]:
    def _want(name: str) -> bool:
        return requested is None or name in requested

    strategies: dict[str, KVSpeculativeDecoder] = {}

    if _want("plain"):
        strategies["plain"] = KVSpeculativeDecoder(draft_model=None, verifier=verifier)

    if _want("ngram"):
        strategies["ngram"] = KVSpeculativeDecoder(
            draft_model=NgramDraftModel(n=4), verifier=verifier
        )

    if _want("neural"):
        from olifant_speculative.draft_models.neural import NeuralDraftModel
        strategies["neural"] = KVSpeculativeDecoder(
            draft_model=NeuralDraftModel(device=neural_device), verifier=verifier
        )

    if _want("olifant-fineweb"):
        strategies["olifant-fineweb"] = KVSpeculativeDecoder(
            draft_model=OlifantDraftModel(
                model_name=olifant_fineweb_model, tokenizer_name=olifant_tokenizer
            ),
            verifier=verifier,
        )

    if _want("olifant-wikitext"):
        strategies["olifant-wikitext"] = KVSpeculativeDecoder(
            draft_model=OlifantDraftModel(
                model_name=olifant_wikitext_model, tokenizer_name=olifant_tokenizer
            ),
            verifier=verifier,
        )

    if olifant_pubmed_model and _want("olifant-pubmed"):
        strategies["olifant-pubmed"] = KVSpeculativeDecoder(
            draft_model=OlifantDraftModel(
                model_name=olifant_pubmed_model, tokenizer_name=olifant_tokenizer
            ),
            verifier=verifier,
        )

    if olifant_eurlex_model and _want("olifant-eurlex"):
        strategies["olifant-eurlex"] = KVSpeculativeDecoder(
            draft_model=OlifantDraftModel(
                model_name=olifant_eurlex_model, tokenizer_name=olifant_tokenizer
            ),
            verifier=verifier,
        )

    # Session recency n-gram (token-level) and confidence-gated hybrid variants.
    if TokenNgramDraftModel is not None and _want("token-ngram"):
        strategies["token-ngram"] = KVSpeculativeDecoder(
            draft_model=TokenNgramDraftModel(tokenizer_name=olifant_tokenizer),
            verifier=verifier,
        )
    hybrid_specs = {} if HybridDraftModel is None else {
        "hybrid-fineweb": olifant_fineweb_model,
        "hybrid-wikitext": olifant_wikitext_model,
        "hybrid-pubmed": olifant_pubmed_model,
        "hybrid-eurlex": olifant_eurlex_model,
    }
    for hybrid_name, model_path in hybrid_specs.items():
        if model_path and _want(hybrid_name):
            strategies[hybrid_name] = KVSpeculativeDecoder(
                draft_model=HybridDraftModel(
                    OlifantDraftModel(
                        model_name=model_path, tokenizer_name=olifant_tokenizer
                    ),
                    beta=hybrid_beta,
                ),
                verifier=verifier,
            )

    return strategies


def main() -> None:
    parser = argparse.ArgumentParser(
        description="KV-cache speculative decoding benchmark"
    )
    parser.add_argument("--model", default="mistralai/Mistral-7B-v0.1")
    parser.add_argument(
        "--dtype", choices=["float16", "bfloat16", "float32"], default="float16"
    )
    parser.add_argument("--k", nargs="+", type=int, default=[3, 5, 8])
    parser.add_argument("--n-prompts", type=int, default=100)
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument(
        "--tasks", nargs="+", default=["general_text"],
        choices=["general_text", "medical", "legal"],
    )
    parser.add_argument("--output", default="results/results_kv.csv")
    parser.add_argument("--olifant-fineweb-model", default="models/olifant-mistral")
    parser.add_argument("--olifant-wikitext-model", default="models/olifant-wikitext")
    parser.add_argument("--olifant-tokenizer", default="mistralai/Mistral-7B-v0.1")
    parser.add_argument("--olifant-pubmed-model", default=None)
    parser.add_argument("--olifant-eurlex-model", default=None)
    parser.add_argument("--strategies", nargs="+", default=None)
    parser.add_argument("--hybrid-beta", type=float, default=0.5,
                        help="Session-memory confidence threshold for hybrid strategies (default: 0.5)")
    parser.add_argument("--neural-device", default="mps",
                        help="Device for the neural draft model (default: mps)")
    parser.add_argument("--resume", action="store_true",
                        help="Skip strategy×k blocks already complete in the output CSV")
    args = parser.parse_args()

    import torch
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    verifier = KVLocalVerifier(
        model_name=args.model, torch_dtype=dtype_map[args.dtype]
    )

    requested = set(args.strategies) if args.strategies else None
    strategies = build_strategies(
        verifier,
        args.olifant_fineweb_model,
        args.olifant_wikitext_model,
        args.olifant_tokenizer,
        args.olifant_pubmed_model,
        args.olifant_eurlex_model,
        requested=requested,
        neural_device=args.neural_device,
        hybrid_beta=args.hybrid_beta,
    )

    if args.strategies:
        unknown = set(args.strategies) - set(strategies)
        if unknown:
            logger.error("Unknown strategies: %s", unknown)
            sys.exit(1)
        strategies = {k: v for k, v in strategies.items() if k in args.strategies}

    prompts = []
    if "general_text" in args.tasks:
        prompts += load_general_text_prompts(n=args.n_prompts)
    if "medical" in args.tasks:
        prompts += load_medical_prompts(n=args.n_prompts)
    if "legal" in args.tasks:
        prompts += load_legal_prompts(n=args.n_prompts)
    logger.info("Total prompts: %d", len(prompts))

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Reference cache: keyed by prompt.id, persists across restarts.
    ref_cache_path = output_path.with_suffix(".references.json")
    cached: dict[str, str] = {}
    if ref_cache_path.exists():
        cached = json.loads(ref_cache_path.read_text(encoding="utf-8"))
        logger.info("Loaded %d cached references from %s", len(cached), ref_cache_path)
    needs_gen = [p for p in prompts if p.id not in cached]
    if needs_gen:
        logger.info("Generating references for %d prompts (cached: %d)...",
                    len(needs_gen), len(cached))
        for prompt in needs_gen:
            out = verifier.generate(prompt.text, num_predict=args.max_tokens)
            cached[prompt.id] = "".join(t.text for t in out.tokens)
        ref_cache_path.write_text(json.dumps(cached, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
        logger.info("Saved reference cache to %s", ref_cache_path)
    for prompt in prompts:
        if prompt.id in cached:
            prompt.reference = cached[prompt.id]

    runner = BenchmarkRunner(
        strategies=strategies,
        k_values=args.k,
        output_path=output_path,
        resume=args.resume,
    )
    runner.run(prompts, max_tokens=args.max_tokens)
    logger.info("Results written to %s", output_path)


if __name__ == "__main__":
    main()
