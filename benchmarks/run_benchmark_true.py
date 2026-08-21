#!/usr/bin/env python3
"""
Olifant true speculative decoding benchmark — uses a local transformers verifier
for genuine batch verification (one forward pass per step).

Usage:
    python benchmarks/run_benchmark_true.py --help
    python benchmarks/run_benchmark_true.py \\
        --model mistralai/Mistral-7B-v0.1 \\
        --tasks general_text medical legal \\
        --strategies plain olifant-fineweb olifant-pubmed olifant-eurlex \\
        --olifant-pubmed-model models/olifant-pubmed \\
        --olifant-eurlex-model models/olifant-eurlex \\
        --k 3 5 8 --n-prompts 20 --max-tokens 100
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
from olifant_speculative.draft_models.neural import NeuralDraftModel
try:  # session-memory strategies (separate work in progress); optional
    from olifant_speculative.draft_models.session_ngram import (
        HybridDraftModel,
        TokenNgramDraftModel,
    )
except ImportError:
    HybridDraftModel = TokenNgramDraftModel = None
from olifant_speculative.verifier_local import LocalVerifier
from olifant_speculative.decoder_true import TrueSpeculativeDecoder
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
logging.getLogger("transformers").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


def build_strategies(
    verifier: LocalVerifier,
    olifant_fineweb_model: str,
    olifant_wikitext_model: str,
    olifant_tokenizer: str,
    olifant_memorized_model: str | None = None,
    olifant_pubmed_model: str | None = None,
    olifant_eurlex_model: str | None = None,
    olifant_wikitext_tribl2_model: str | None = None,
    olifant_pubmed_tribl2_model: str | None = None,
    olifant_eurlex_tribl2_model: str | None = None,
    requested: set[str] | None = None,
    neural_device: str = "cpu",
    hybrid_beta: float = 0.5,
) -> dict[str, TrueSpeculativeDecoder]:
    """Build only the strategies that are actually requested.

    NeuralDraftModel and OlifantDraftModel both load eagerly (TinyLlama ~2.2 GB;
    timblserver ibase ~70 s). All models are gated by _want() so that
    --strategies filters avoid unnecessary startup cost and OOM risk.
    """
    def _want(name: str) -> bool:
        return requested is None or name in requested

    strategies: dict[str, TrueSpeculativeDecoder] = {}

    # Plain baseline: no draft model, sequential local generation.
    if _want("plain"):
        strategies["plain"] = TrueSpeculativeDecoder(draft_model=None, verifier=verifier)

    # N-gram (text fallback path — word-level, not natively token-aligned).
    if _want("ngram"):
        strategies["ngram"] = TrueSpeculativeDecoder(
            draft_model=NgramDraftModel(n=4),
            verifier=verifier,
        )

    # Neural draft model — only load TinyLlama if explicitly requested.
    if _want("neural"):
        strategies["neural"] = TrueSpeculativeDecoder(
            draft_model=NeuralDraftModel(device=neural_device),
            verifier=verifier,
        )

    # Olifant models (native draft_ids — fully token-aligned).
    if _want("olifant-fineweb"):
        strategies["olifant-fineweb"] = TrueSpeculativeDecoder(
            draft_model=OlifantDraftModel(
                model_name=olifant_fineweb_model,
                tokenizer_name=olifant_tokenizer,
            ),
            verifier=verifier,
        )
    if _want("olifant-wikitext"):
        strategies["olifant-wikitext"] = TrueSpeculativeDecoder(
            draft_model=OlifantDraftModel(
                model_name=olifant_wikitext_model,
                tokenizer_name=olifant_tokenizer,
            ),
            verifier=verifier,
        )
    if olifant_memorized_model:
        strategies["olifant-memorized"] = TrueSpeculativeDecoder(
            draft_model=OlifantDraftModel(
                model_name=olifant_memorized_model,
                tokenizer_name=olifant_tokenizer,
            ),
            verifier=verifier,
        )
    if olifant_pubmed_model:
        strategies["olifant-pubmed"] = TrueSpeculativeDecoder(
            draft_model=OlifantDraftModel(
                model_name=olifant_pubmed_model,
                tokenizer_name=olifant_tokenizer,
            ),
            verifier=verifier,
        )
    if olifant_eurlex_model:
        strategies["olifant-eurlex"] = TrueSpeculativeDecoder(
            draft_model=OlifantDraftModel(
                model_name=olifant_eurlex_model,
                tokenizer_name=olifant_tokenizer,
            ),
            verifier=verifier,
        )

    # Session recency n-gram (token-level) and confidence-gated hybrid variants.
    if TokenNgramDraftModel is not None and _want("token-ngram"):
        strategies["token-ngram"] = TrueSpeculativeDecoder(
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
            strategies[hybrid_name] = TrueSpeculativeDecoder(
                draft_model=HybridDraftModel(
                    OlifantDraftModel(
                        model_name=model_path,
                        tokenizer_name=olifant_tokenizer,
                    ),
                    beta=hybrid_beta,
                ),
                verifier=verifier,
            )

    # TRIBL2 variants (hybrid IB1/IGTree — higher acceptance, slower per-query).
    if olifant_wikitext_tribl2_model:
        strategies["olifant-wikitext-tribl2"] = TrueSpeculativeDecoder(
            draft_model=OlifantDraftModel(
                model_name=olifant_wikitext_tribl2_model,
                tokenizer_name=olifant_tokenizer,
            ),
            verifier=verifier,
        )
    if olifant_pubmed_tribl2_model:
        strategies["olifant-pubmed-tribl2"] = TrueSpeculativeDecoder(
            draft_model=OlifantDraftModel(
                model_name=olifant_pubmed_tribl2_model,
                tokenizer_name=olifant_tokenizer,
            ),
            verifier=verifier,
        )
    if olifant_eurlex_tribl2_model:
        strategies["olifant-eurlex-tribl2"] = TrueSpeculativeDecoder(
            draft_model=OlifantDraftModel(
                model_name=olifant_eurlex_tribl2_model,
                tokenizer_name=olifant_tokenizer,
            ),
            verifier=verifier,
        )
    return strategies


def main() -> None:
    parser = argparse.ArgumentParser(
        description="True speculative decoding benchmark (local transformers verifier)"
    )
    parser.add_argument(
        "--model", default="mistralai/Mistral-7B-v0.1",
        help="HuggingFace model ID or local path for the verifier (default: mistralai/Mistral-7B-v0.1)"
    )
    parser.add_argument(
        "--dtype", choices=["float16", "bfloat16", "float32"], default="float16",
        help="Model dtype (default: float16). Use float32 on CPU if float16 is unstable."
    )
    parser.add_argument("--k", nargs="+", type=int, default=[3, 5, 8])
    parser.add_argument("--n-prompts", type=int, default=100)
    parser.add_argument("--max-tokens", type=int, default=200)
    parser.add_argument(
        "--tasks", nargs="+", default=["general_text"],
        choices=["general_text", "code", "medical", "legal"],
    )
    parser.add_argument("--output", default="results/results_true.csv")
    parser.add_argument("--resume", action="store_true",
                        help="Skip strategy×k blocks already complete in the output CSV")
    parser.add_argument(
        "--olifant-fineweb-model", default="models/olifant-mistral",
    )
    parser.add_argument(
        "--olifant-wikitext-model", default="models/olifant-wikitext",
    )
    parser.add_argument(
        "--olifant-tokenizer", default="mistralai/Mistral-7B-v0.1",
    )
    parser.add_argument("--olifant-memorized-model", default=None)
    parser.add_argument("--olifant-pubmed-model", default=None)
    parser.add_argument("--olifant-eurlex-model", default=None)
    parser.add_argument("--hybrid-beta", type=float, default=0.5,
                        help="Session-memory confidence threshold for hybrid strategies (default: 0.5)")
    parser.add_argument("--neural-device", default="cpu",
                        help="Device for neural draft model: cpu, mps, cuda (default: cpu)")
    parser.add_argument("--olifant-wikitext-tribl2-model", default=None)
    parser.add_argument("--olifant-pubmed-tribl2-model", default=None)
    parser.add_argument("--olifant-eurlex-tribl2-model", default=None)
    parser.add_argument("--n-medical-prompts", type=int, default=100)
    parser.add_argument("--n-legal-prompts", type=int, default=100)
    parser.add_argument(
        "--strategies", nargs="+", default=None,
        help="Subset of strategies to run. "
             "Choices: plain ngram neural token-ngram olifant-fineweb olifant-wikitext "
             "hybrid-fineweb hybrid-wikitext hybrid-pubmed hybrid-eurlex "
             "olifant-memorized olifant-pubmed olifant-eurlex "
             "olifant-wikitext-tribl2 olifant-pubmed-tribl2 olifant-eurlex-tribl2"
    )
    args = parser.parse_args()

    import torch
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }

    verifier = LocalVerifier(model_name=args.model, torch_dtype=dtype_map[args.dtype])

    requested = set(args.strategies) if args.strategies else None
    strategies = build_strategies(
        verifier,
        args.olifant_fineweb_model,
        args.olifant_wikitext_model,
        args.olifant_tokenizer,
        args.olifant_memorized_model,
        args.olifant_pubmed_model,
        args.olifant_eurlex_model,
        args.olifant_wikitext_tribl2_model,
        args.olifant_pubmed_tribl2_model,
        args.olifant_eurlex_tribl2_model,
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

    # ── Load prompts ──────────────────────────────────────────────────────────
    prompts = []
    if "general_text" in args.tasks:
        logger.info("Loading %d WikiText prompts...", args.n_prompts)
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

    # ── Run benchmark ─────────────────────────────────────────────────────────
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # ── Generate references for ROUGE-L ──────────────────────────────────────
    ref_cache_path = output_path.with_suffix(".references.json")
    cached: dict[str, str] = {}
    if ref_cache_path.exists():
        cached = json.loads(ref_cache_path.read_text(encoding="utf-8"))
        logger.info("Loaded %d cached references from %s", len(cached), ref_cache_path)

    needs_gen = [p for p in prompts if p.task in ("general_text", "medical", "legal") and p.id not in cached]
    if needs_gen:
        logger.info("Generating references for %d prompts (cached: %d)...", len(needs_gen), len(cached))
        for prompt in needs_gen:
            out = verifier.generate(prompt.text, num_predict=args.max_tokens)
            cached[prompt.id] = "".join(t.text for t in out.tokens)
        ref_cache_path.write_text(json.dumps(cached, ensure_ascii=False, indent=2), encoding="utf-8")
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
