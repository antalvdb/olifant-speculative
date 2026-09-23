"""Prompt lookup decoding vs session memory, KV-cached regime (ARR reviews, Job A).

Three drafters inside the unmodified KVSpeculativeDecoder / KVLocalVerifier
harness, plus the plain baseline:

    pld-earliest  prompt lookup, earliest match (Saxena's reference behaviour)
    pld-recent    prompt lookup, most recent match (recency alone)
    token-ngram   session memory, constructed exactly as in run_benchmark_kv.py
    token-ngram-gated  session memory with the confidence gate at beta=0.5, as in
                  run_learning_curve.py (optional, via --arms)

Same prompts, greedy decoding, draft lengths and float16 verifier as
results/results_hybrid_kv.csv. Additions are measurement only: a proxy around
the drafter times each draft call and keeps the generated token ids.

Blocks run task -> k -> arm so that an interrupted run leaves complete
three-way comparisons. Restarting resumes after the last complete block.

Usage:
    /Users/antalb/opt/miniconda3/envs/ml3.12/bin/python benchmarks/run_pld_comparison.py

500-token comparison, matching run_learning_curve.py (30 prompts, k=5):
    ... benchmarks/run_pld_comparison.py --tasks legal general_text --k 5 \
        --n-prompts 30 --max-tokens 500 --references "" \
        --arms pld-earliest pld-recent token-ngram-gated token-ngram \
        --output results/results_pld_kv_500tok.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from olifant_speculative.benchmark.datasets import (
    load_general_text_prompts,
    load_legal_prompts,
    load_medical_prompts,
)
from olifant_speculative.benchmark.metrics import compute_rouge_l
from olifant_speculative.decoder_kv import KVSpeculativeDecoder
from olifant_speculative.decoder_kv_penalty import PenalizedKVSpeculativeDecoder
from olifant_speculative.draft_models.prompt_lookup_ref import (
    GatedPromptLookupDraftModel,
    PromptLookupRefDraftModel,
)
try:  # session memory is part of the follow-up work and optional in the public release
    from olifant_speculative.draft_models.session_ngram import TokenNgramDraftModel
except ImportError:
    TokenNgramDraftModel = None
from olifant_speculative.verifier_local_kv import KVLocalVerifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("transformers").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

LOADERS = {
    "general_text": load_general_text_prompts,
    "medical": load_medical_prompts,
    "legal": load_legal_prompts,
}
FIELDS = [
    "strategy", "task", "k", "prompt_id", "tokens_per_second",
    "mean_accepted_length", "acceptance_rate", "n_tokens_generated",
    "wall_time_seconds", "rouge_l", "n_steps", "n_proposed", "n_accepted",
    "draft_calls", "draft_empty", "draft_seconds", "timestamp",
]


class TimedDrafter:
    """Measurement proxy: times draft calls and keeps the running id list.

    The decoder mutates its context list in place, so the reference held from
    the last draft call is the complete sequence once generate() returns.
    """

    def __init__(self, inner) -> None:
        self.inner = inner
        self.reset()

    def reset(self) -> None:
        self.seconds = 0.0
        self.calls = 0
        self.empty = 0
        self.context_ids: list[int] | None = None

    @property
    def name(self) -> str:
        return self.inner.name

    def draft_ids(self, context_ids: list[int], k: int) -> list[int]:
        t0 = time.perf_counter()
        out = self.inner.draft_ids(context_ids, k)
        self.seconds += time.perf_counter() - t0
        self.calls += 1
        self.empty += not out
        self.context_ids = context_ids
        return out


def completed_blocks(path: Path, n_prompts: int) -> tuple[set, list[dict]]:
    if not path.exists():
        return set(), []
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    counts: dict[tuple, int] = {}
    for r in rows:
        key = (r["task"], r["strategy"], int(r["k"]))
        counts[key] = counts.get(key, 0) + 1
    done = {key for key, n in counts.items() if n == n_prompts}
    keep = [r for r in rows if (r["task"], r["strategy"], int(r["k"])) in done]
    return done, keep


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="mistralai/Mistral-7B-v0.1")
    parser.add_argument("--tasks", nargs="+", default=["general_text", "medical", "legal"])
    parser.add_argument("--k", nargs="+", type=int, default=[5, 3, 8])
    parser.add_argument("--n-prompts", type=int, default=100)
    parser.add_argument("--max-tokens", type=int, default=100)
    parser.add_argument("--max-ngram", type=int, default=3)
    parser.add_argument("--repetition-penalty", type=float, default=None,
                        help="CTRL repetition penalty theta on the verifier (greedy); "
                             "omit for plain greedy decoding")
    parser.add_argument("--arms", nargs="+",
                        default=["pld-earliest", "pld-recent", "token-ngram"])
    parser.add_argument("--output", default="results/results_pld_kv.csv")
    parser.add_argument("--references", default="results/results_hybrid_kv.references.json")
    args = parser.parse_args()

    import torch
    verifier = KVLocalVerifier(model_name=args.model, torch_dtype=torch.float16)
    tok = verifier.tokenizer

    builders = {
        "pld-earliest": lambda: PromptLookupRefDraftModel(args.max_ngram, "earliest"),
        "pld-recent": lambda: PromptLookupRefDraftModel(args.max_ngram, "recent"),
        "token-ngram": lambda: TokenNgramDraftModel(tokenizer_name=args.model),
        "token-ngram-gated": lambda: TokenNgramDraftModel(tokenizer_name=args.model, beta=0.5),
        # gated prompt lookup (most recent match): order floor and/or agreement gate
        "pld-gated-n2": lambda: GatedPromptLookupDraftModel(args.max_ngram, min_ngram=2),
        "pld-gated-n3": lambda: GatedPromptLookupDraftModel(args.max_ngram, min_ngram=3),
        "pld-gated-a1": lambda: GatedPromptLookupDraftModel(args.max_ngram, agreement=1.0),
        "pld-gated-n2a1": lambda: GatedPromptLookupDraftModel(args.max_ngram, min_ngram=2, agreement=1.0),
    }
    if TokenNgramDraftModel is None and any(a.startswith("token-ngram") for a in args.arms):
        parser.error("token-ngram arms need olifant_speculative.draft_models.session_ngram, "
                     "which is not part of this release; use the pld-* arms")
    arms = {name: TimedDrafter(builders[name]()) for name in args.arms}
    references = (json.loads(Path(args.references).read_text(encoding="utf-8"))
                  if args.references else {})

    out_path = Path(args.output)
    ids_path = out_path.with_suffix(".ids.jsonl")
    done, keep = completed_blocks(out_path, args.n_prompts)
    if done:
        logger.info("Resuming: %d complete blocks kept", len(done))

    with open(out_path, "w", newline="", encoding="utf-8") as fh, \
            open(ids_path, "a", encoding="utf-8") as ids_fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(keep)
        fh.flush()

        for task in args.tasks:
            prompts = LOADERS[task](n=args.n_prompts)
            blocks = [("plain", 0)] + [(arm, k) for k in args.k for arm in arms]
            for strategy, k in blocks:
                if (task, strategy, k) in done:
                    continue
                drafter = arms.get(strategy)
                if args.repetition_penalty:
                    decoder = PenalizedKVSpeculativeDecoder(
                        draft_model=drafter, verifier=verifier, k=k or 1,
                        theta=args.repetition_penalty)
                else:
                    decoder = KVSpeculativeDecoder(draft_model=drafter, verifier=verifier,
                                                   k=k or 1)
                logger.info("Block %s / %s / k=%d", task, strategy, k)
                t_block = time.time()
                for prompt in prompts:
                    if drafter:
                        drafter.reset()
                    started = time.time()
                    gen = decoder.generate(prompt.text, max_tokens=args.max_tokens)
                    ref = references.get(prompt.id)
                    writer.writerow({
                        "strategy": strategy, "task": task, "k": k,
                        "prompt_id": prompt.id,
                        "tokens_per_second": gen.tokens_per_second,
                        "mean_accepted_length": gen.mean_accepted_length,
                        "acceptance_rate": gen.acceptance_rate,
                        "n_tokens_generated": gen.n_tokens_generated,
                        "wall_time_seconds": gen.wall_time_seconds,
                        "rouge_l": compute_rouge_l(gen.text, ref) if ref else "",
                        "n_steps": gen.n_steps,
                        "n_proposed": gen.n_draft_tokens_proposed,
                        "n_accepted": gen.n_draft_tokens_accepted,
                        "draft_calls": drafter.calls if drafter else 0,
                        "draft_empty": drafter.empty if drafter else 0,
                        "draft_seconds": drafter.seconds if drafter else 0.0,
                        "timestamp": started,
                    })
                    fh.flush()
                    record = {"strategy": strategy, "task": task, "k": k,
                              "prompt_id": prompt.id, "text": gen.text,
                              "steps": gen.steps, "step_times": gen.step_times}
                    if getattr(decoder, "last_ids", None) is not None:
                        record["ids"] = decoder.last_ids
                    elif drafter and drafter.context_ids is not None:
                        n_prompt = len(tok.encode(prompt.text, add_special_tokens=True))
                        record["ids"] = drafter.context_ids[n_prompt:n_prompt + args.max_tokens]
                    ids_fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    ids_fh.flush()
                logger.info("Block done in %.0f s", time.time() - t_block)

    logger.info("Results written to %s", out_path)


if __name__ == "__main__":
    main()
