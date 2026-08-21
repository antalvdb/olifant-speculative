#!/usr/bin/env python3
"""
Full energy benchmark for all speculative decoding strategies.

Measures CPU+GPU+ANE power draw (via powermetrics) and computes joules per
100 tokens for every strategy × k × task combination, producing a table
suitable for the paper's energy-efficiency section.

Setup — start powermetrics in a SEPARATE terminal first (sudo required):

    sudo powermetrics --samplers cpu_power,gpu_power,ane_power \\
        -i 1000 -f plist > /tmp/olifant_power.txt

Then run this script:

    conda run -n ml3.12 --no-capture-output python benchmarks/measure_energy_full.py \\
        --olifant-fineweb-model models/olifant-fineweb-nodist \\
        --olifant-wikitext-model models/olifant-wikitext-nodist \\
        --olifant-pubmed-model models/olifant-pubmed-nodist \\
        --olifant-eurlex-model models/olifant-eurlex-nodist \\
        --power-log /tmp/olifant_power.txt \\
        --output results/energy_full.csv --resume
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from olifant_speculative.verifier_local import LocalVerifier
from olifant_speculative.decoder_true import TrueSpeculativeDecoder
from olifant_speculative.verifier_local_kv import KVLocalVerifier
from olifant_speculative.decoder_kv import KVSpeculativeDecoder
from olifant_speculative.draft_models.olifant import OlifantDraftModel
from olifant_speculative.draft_models.ngram import NgramDraftModel
from olifant_speculative.draft_models.neural import NeuralDraftModel
from olifant_speculative.benchmark.datasets import (
    load_general_text_prompts,
    load_medical_prompts,
    load_legal_prompts,
    Prompt,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logging.getLogger("transformers").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)

FIELDNAMES = [
    "strategy", "task", "k",
    "n_prompts", "n_tokens",
    "tokens_per_second", "acceptance_rate",
    "mean_power_w", "energy_joules", "joules_per_100_tokens",
]


# ── powermetrics parsing ──────────────────────────────────────────────────────

def _count_samples(log_path: Path) -> int:
    try:
        text = log_path.read_text(errors="replace")
        return text.count("Combined Power (CPU + GPU + ANE):")
    except FileNotFoundError:
        return 0


def _mean_power_mw(log_path: Path, from_sample: int, to_sample: int) -> float:
    text = log_path.read_text(errors="replace")
    readings: list[float] = []
    for line in text.splitlines():
        if "Combined Power (CPU + GPU + ANE):" in line:
            try:
                readings.append(float(line.split(":")[1].strip().split()[0]))
            except (IndexError, ValueError):
                pass
    window = readings[from_sample:to_sample]
    return sum(window) / len(window) if window else 0.0


# ── block measurement ─────────────────────────────────────────────────────────

def measure_block(
    strategy_name: str,
    task: str,
    k: int,
    decoder: TrueSpeculativeDecoder,
    prompts: list[Prompt],
    max_tokens: int,
    log_path: Path,
) -> dict:
    logger.info("Measuring %s / %s / k=%d (%d prompts)", strategy_name, task, k, len(prompts))

    sample_start = _count_samples(log_path)
    t0 = time.perf_counter()

    n_tokens = n_accepted = n_proposed = 0
    decoder.k = k
    for prompt in prompts:
        result = decoder.generate(prompt.text, max_tokens=max_tokens)
        n_tokens += result.n_tokens_generated
        n_accepted += result.n_draft_tokens_accepted
        n_proposed += result.n_draft_tokens_proposed

    wall = time.perf_counter() - t0
    sample_end = _count_samples(log_path)

    power_mw = _mean_power_mw(log_path, sample_start, sample_end)
    energy_j = (power_mw / 1000) * wall
    j_per_100 = energy_j / n_tokens * 100 if n_tokens else 0.0
    tps = n_tokens / wall if wall > 0 else 0.0
    acc = n_accepted / n_proposed if n_proposed > 0 else 0.0

    logger.info(
        "  tps=%.2f  power=%.1f W  energy=%.1f J  J/100tok=%.2f  acc=%.1f%%  samples=%d",
        tps, power_mw / 1000, energy_j, j_per_100, acc * 100, sample_end - sample_start,
    )
    return {
        "strategy": strategy_name,
        "task": task,
        "k": k,
        "n_prompts": len(prompts),
        "n_tokens": n_tokens,
        "tokens_per_second": round(tps, 3),
        "acceptance_rate": round(acc, 4),
        "mean_power_w": round(power_mw / 1000, 2),
        "energy_joules": round(energy_j, 2),
        "joules_per_100_tokens": round(j_per_100, 3),
    }


# ── resume helpers ────────────────────────────────────────────────────────────

def load_completed(output_path: Path) -> set[tuple[str, str, int]]:
    """Return set of (strategy, task, k) tuples already in the output CSV."""
    done: set[tuple[str, str, int]] = set()
    if not output_path.exists():
        return done
    with open(output_path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            done.add((row["strategy"], row["task"], int(row["k"])))
    logger.info("Resume: %d blocks already complete", len(done))
    return done


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Full energy benchmark (requires powermetrics in a separate terminal)"
    )
    parser.add_argument("--model", default="mistralai/Mistral-7B-v0.1")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--power-log", required=True, help="Path to running powermetrics output")
    parser.add_argument("--k", nargs="+", type=int, default=[3, 5, 8])
    parser.add_argument("--n-prompts", type=int, default=100)
    parser.add_argument("--max-tokens", type=int, default=100)
    parser.add_argument("--tasks", nargs="+", default=["general_text", "medical", "legal"],
                        choices=["general_text", "medical", "legal"])
    parser.add_argument("--olifant-fineweb-model", default="models/olifant-fineweb-nodist")
    parser.add_argument("--olifant-wikitext-model", default="models/olifant-wikitext-nodist")
    parser.add_argument("--olifant-pubmed-model", default="models/olifant-pubmed-nodist")
    parser.add_argument("--olifant-eurlex-model", default="models/olifant-eurlex-nodist")
    parser.add_argument("--olifant-tokenizer", default="mistralai/Mistral-7B-v0.1")
    parser.add_argument("--neural-device", default="cpu",
                        help="Device for neural draft model: cpu, mps, cuda (default: cpu)")
    parser.add_argument("--strategies", nargs="+", default=None,
                        help="Subset of strategies to run (default: all)")
    parser.add_argument("--output", default="results/energy_full.csv")
    parser.add_argument("--resume", action="store_true",
                        help="Skip strategy×task×k blocks already in the output CSV")
    parser.add_argument("--kv-cache", action="store_true",
                        help="Use the KV-cached verifier/decoder instead of the "
                             "no-cache batch verifier")
    args = parser.parse_args()

    log_path = Path(args.power_log)
    if not log_path.exists():
        logger.error(
            "Power log not found: %s\n"
            "Start powermetrics first in a separate terminal:\n"
            "  sudo powermetrics --samplers cpu_power,gpu_power,ane_power -i 1000 -f text > %s",
            log_path, log_path,
        )
        sys.exit(1)

    n_samples = _count_samples(log_path)
    if n_samples < 2:
        logger.error(
            "powermetrics log has only %d sample(s) — wait for it to accumulate a few seconds of data before starting.",
            n_samples,
        )
        sys.exit(1)
    logger.info("powermetrics log has %d samples so far — good.", n_samples)

    import torch
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}

    logger.info("Loading verifier %s (kv_cache=%s)…", args.model, args.kv_cache)
    if args.kv_cache:
        verifier = KVLocalVerifier(model_name=args.model, torch_dtype=dtype_map[args.dtype])
        Decoder = KVSpeculativeDecoder
    else:
        verifier = LocalVerifier(model_name=args.model, torch_dtype=dtype_map[args.dtype])
        Decoder = TrueSpeculativeDecoder

    # ── load prompts ──────────────────────────────────────────────────────────
    prompts_by_task: dict[str, list[Prompt]] = {}
    if "general_text" in args.tasks:
        prompts_by_task["general_text"] = load_general_text_prompts(n=args.n_prompts)
    if "medical" in args.tasks:
        prompts_by_task["medical"] = load_medical_prompts(n=args.n_prompts)
    if "legal" in args.tasks:
        prompts_by_task["legal"] = load_legal_prompts(n=args.n_prompts)

    # ── warm up MPS ───────────────────────────────────────────────────────────
    logger.info("Warming up MPS (5 tokens)…")
    first_prompts = next(iter(prompts_by_task.values()))
    Decoder(draft_model=None, verifier=verifier, k=1).generate(
        first_prompts[0].text, max_tokens=5
    )

    # ── build strategies ──────────────────────────────────────────────────────
    requested = set(args.strategies) if args.strategies else None
    def want(name: str) -> bool:
        return requested is None or name in requested

    all_strategies: dict[str, TrueSpeculativeDecoder] = {}
    if want("plain"):
        all_strategies["plain"] = Decoder(draft_model=None, verifier=verifier)
    if want("ngram"):
        all_strategies["ngram"] = Decoder(
            draft_model=NgramDraftModel(n=4), verifier=verifier
        )
    if want("neural"):
        all_strategies["neural"] = Decoder(
            draft_model=NeuralDraftModel(device=args.neural_device), verifier=verifier
        )
    if want("olifant-fineweb"):
        all_strategies["olifant-fineweb"] = Decoder(
            draft_model=OlifantDraftModel(
                model_name=args.olifant_fineweb_model,
                tokenizer_name=args.olifant_tokenizer,
            ),
            verifier=verifier,
        )
    if want("olifant-wikitext"):
        all_strategies["olifant-wikitext"] = Decoder(
            draft_model=OlifantDraftModel(
                model_name=args.olifant_wikitext_model,
                tokenizer_name=args.olifant_tokenizer,
            ),
            verifier=verifier,
        )
    if want("olifant-pubmed"):
        all_strategies["olifant-pubmed"] = Decoder(
            draft_model=OlifantDraftModel(
                model_name=args.olifant_pubmed_model,
                tokenizer_name=args.olifant_tokenizer,
            ),
            verifier=verifier,
        )
    if want("olifant-eurlex"):
        all_strategies["olifant-eurlex"] = Decoder(
            draft_model=OlifantDraftModel(
                model_name=args.olifant_eurlex_model,
                tokenizer_name=args.olifant_tokenizer,
            ),
            verifier=verifier,
        )

    # ── run ───────────────────────────────────────────────────────────────────
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    completed = load_completed(output_path) if args.resume else set()

    # Collect already-done rows to re-write them at the top of the new CSV.
    existing_rows: list[dict] = []
    if args.resume and output_path.exists():
        with open(output_path, newline="", encoding="utf-8") as fh:
            existing_rows = list(csv.DictReader(fh))

    results: list[dict] = []
    with open(output_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDNAMES)
        writer.writeheader()
        for row in existing_rows:
            writer.writerow(row)
        fh.flush()

        for strategy_name, decoder in all_strategies.items():
            for task, prompts in prompts_by_task.items():
                for k in args.k:
                    if (strategy_name, task, k) in completed:
                        logger.info("Skipping %s / %s / k=%d (already done)", strategy_name, task, k)
                        continue
                    row = measure_block(
                        strategy_name, task, k, decoder, prompts, args.max_tokens, log_path
                    )
                    results.append(row)
                    writer.writerow(row)
                    fh.flush()

    # ── summary table ─────────────────────────────────────────────────────────
    all_rows = existing_rows + results
    print("\n" + "=" * 100)
    print(f"{'Strategy':<20} {'Task':<14} {'k':>3}  {'tps':>6}  {'W':>7}  {'J/100tok':>10}  {'tok/J':>7}  {'Acc':>7}")
    print("-" * 100)
    plain_j: dict[tuple[str, int], float] = {
        (r["task"], int(r["k"])): float(r["joules_per_100_tokens"])
        for r in all_rows if r["strategy"] == "plain"
    }
    for r in all_rows:
        key = (r["task"], int(r["k"]))
        baseline = plain_j.get(key)
        ratio = f"  ({baseline/float(r['joules_per_100_tokens']):.2f}×)" if baseline and r["strategy"] != "plain" else ""
        tps = float(r["tokens_per_second"])
        w = float(r["mean_power_w"])
        tok_per_j = tps / w if w > 0 else 0.0
        print(
            f"{r['strategy']:<20} {r['task']:<14} {r['k']:>3}  "
            f"{tps:>6.2f}  {w:>7.1f}  "
            f"{float(r['joules_per_100_tokens']):>10.3f}  {tok_per_j:>7.4f}{ratio}"
        )
    print("=" * 90)
    logger.info("Results written to %s (%d blocks)", output_path, len(all_rows))


if __name__ == "__main__":
    main()
