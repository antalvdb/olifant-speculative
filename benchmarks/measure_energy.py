#!/usr/bin/env python3
"""
Energy measurement for speculative decoding strategies.

Measures wall-clock time and average GPU+CPU power draw per strategy,
then computes joules per 100 tokens generated.

Requires powermetrics running in a SEPARATE terminal (sudo needed):

    sudo powermetrics --samplers cpu_power,gpu_power,ane_power \\
        -i 1000 -f text > /tmp/olifant_power.txt

Then run this script:

    conda run -n ml3.12 --no-capture-output python benchmarks/measure_energy.py \\
        --power-log /tmp/olifant_power.txt \\
        --olifant-eurlex-model models/olifant-eurlex \\
        --n-prompts 20 --max-tokens 100 \\
        --output results/energy.csv

Strategies measured: plain, olifant-eurlex, neural (TinyLlama-1.1B).
All use the no-KV-cache local verifier so results are directly comparable
to the main throughput experiments.
"""
from __future__ import annotations

import argparse
import csv
import logging
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from olifant_speculative.verifier_local import LocalVerifier
from olifant_speculative.decoder_true import TrueSpeculativeDecoder
from olifant_speculative.draft_models.olifant import OlifantDraftModel
from olifant_speculative.draft_models.neural import NeuralDraftModel
from olifant_speculative.benchmark.datasets import load_legal_prompts

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logging.getLogger("transformers").setLevel(logging.WARNING)
logger = logging.getLogger(__name__)


# ── power log parsing ─────────────────────────────────────────────────────────

def _count_samples(log_path: Path) -> int:
    """Count number of completed powermetrics samples in the log so far."""
    try:
        text = log_path.read_text(errors="replace")
        return text.count("Combined Power (CPU + GPU + ANE):")
    except FileNotFoundError:
        return 0


def _parse_combined_power(log_path: Path, from_sample: int, to_sample: int) -> float:
    """Return mean combined power (mW) between sample indices [from, to)."""
    text = log_path.read_text(errors="replace")
    readings = []
    for line in text.splitlines():
        if "Combined Power (CPU + GPU + ANE):" in line:
            try:
                mw = float(line.split(":")[1].strip().split()[0])
                readings.append(mw)
            except (IndexError, ValueError):
                pass
    window = readings[from_sample:to_sample]
    if not window:
        return 0.0
    return sum(window) / len(window)


# ── measurement harness ───────────────────────────────────────────────────────

def measure_strategy(
    name: str,
    decoder: TrueSpeculativeDecoder,
    prompts: list,
    max_tokens: int,
    k: int,
    log_path: Path,
) -> dict:
    logger.info("Measuring: %s (k=%d, %d prompts × %d tokens)", name, k, len(prompts), max_tokens)

    sample_start = _count_samples(log_path)
    t0 = time.perf_counter()

    n_tokens = n_accepted = n_proposed = 0
    for prompt in prompts:
        decoder.k = k
        result = decoder.generate(prompt.text, max_tokens)
        n_tokens += result.n_tokens_generated
        n_accepted += result.n_draft_tokens_accepted
        n_proposed += result.n_draft_tokens_proposed

    wall = time.perf_counter() - t0
    sample_end = _count_samples(log_path)

    mean_power_mw = _parse_combined_power(log_path, sample_start, sample_end)
    energy_j = (mean_power_mw / 1000) * wall          # watts × seconds = joules
    energy_per_100tok = energy_j / n_tokens * 100 if n_tokens else 0
    tps = n_tokens / wall if wall > 0 else 0
    acc = n_accepted / n_proposed if n_proposed > 0 else 0

    logger.info(
        "  tps=%.2f  power=%.1f W  energy=%.2f J  J/100tok=%.2f  acc=%.1f%%  samples=%d",
        tps, mean_power_mw / 1000, energy_j, energy_per_100tok, acc * 100,
        sample_end - sample_start,
    )
    return {
        "strategy": name,
        "k": k,
        "n_prompts": len(prompts),
        "n_tokens": n_tokens,
        "wall_seconds": round(wall, 2),
        "tokens_per_second": round(tps, 3),
        "acceptance_rate": round(acc, 4),
        "mean_power_w": round(mean_power_mw / 1000, 2),
        "energy_joules": round(energy_j, 2),
        "joules_per_100_tokens": round(energy_per_100tok, 3),
    }


# ── main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Energy measurement for speculative decoding")
    parser.add_argument("--model", default="mistralai/Mistral-7B-v0.1")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--olifant-eurlex-model", default="models/olifant-eurlex")
    parser.add_argument("--olifant-tokenizer", default="mistralai/Mistral-7B-v0.1")
    parser.add_argument("--neural-model", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    parser.add_argument("--neural-device", default="mps", help="Device for neural draft model (default: mps)")
    parser.add_argument("--k", type=int, default=8)
    parser.add_argument("--n-prompts", type=int, default=20)
    parser.add_argument("--max-tokens", type=int, default=100)
    parser.add_argument("--power-log", required=True, help="Path to powermetrics output file")
    parser.add_argument("--output", default="results/energy.csv")
    parser.add_argument(
        "--strategies", nargs="+", default=["plain", "olifant-eurlex", "neural"],
        choices=["plain", "olifant-eurlex", "neural"],
    )
    args = parser.parse_args()

    log_path = Path(args.power_log)
    if not log_path.exists():
        logger.error(
            "Power log not found: %s\n"
            "Start powermetrics first:\n"
            "  sudo powermetrics --samplers cpu_power,gpu_power,ane_power "
            "-i 1000 -f text > %s",
            log_path, log_path,
        )
        sys.exit(1)

    import torch
    dtype_map = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}

    logger.info("Loading verifier…")
    verifier = LocalVerifier(model_name=args.model, torch_dtype=dtype_map[args.dtype])

    logger.info("Loading %d legal prompts…", args.n_prompts)
    prompts = load_legal_prompts(n=args.n_prompts)

    # Warm up MPS to avoid cold-start noise in first measurement.
    logger.info("Warming up MPS (5 tokens)…")
    TrueSpeculativeDecoder(draft_model=None, verifier=verifier, k=1).generate(
        prompts[0].text, max_tokens=5
    )

    results = []

    if "plain" in args.strategies:
        decoder = TrueSpeculativeDecoder(draft_model=None, verifier=verifier, k=args.k)
        results.append(measure_strategy("plain", decoder, prompts, args.max_tokens, args.k, log_path))

    if "olifant-eurlex" in args.strategies:
        draft = OlifantDraftModel(
            model_name=args.olifant_eurlex_model,
            tokenizer_name=args.olifant_tokenizer,
        )
        decoder = TrueSpeculativeDecoder(draft_model=draft, verifier=verifier, k=args.k)
        results.append(measure_strategy(
            "olifant-eurlex", decoder, prompts, args.max_tokens, args.k, log_path
        ))

    if "neural" in args.strategies:
        logger.info("Loading TinyLlama draft model on %s…", args.neural_device)
        neural_draft = NeuralDraftModel(model_name=args.neural_model, device=args.neural_device)
        decoder = TrueSpeculativeDecoder(draft_model=neural_draft, verifier=verifier, k=args.k)
        results.append(measure_strategy(
            "neural", decoder, prompts, args.max_tokens, args.k, log_path
        ))

    # ── report ────────────────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print(f"{'Strategy':<18} {'tps':>6} {'Power (W)':>10} {'J/100tok':>10} {'Acc':>7}")
    print("-" * 72)
    plain_j = next((r["joules_per_100_tokens"] for r in results if r["strategy"] == "plain"), None)
    for r in results:
        ratio = f"  ({plain_j/r['joules_per_100_tokens']:.2f}× cheaper)" if plain_j and r["strategy"] != "plain" else ""
        print(
            f"{r['strategy']:<18} {r['tokens_per_second']:>6.2f} "
            f"{r['mean_power_w']:>10.1f} {r['joules_per_100_tokens']:>10.3f}"
            f"  {r['acceptance_rate']*100:>5.1f}%{ratio}"
        )
    print("=" * 72)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    logger.info("Results written to %s", out)


if __name__ == "__main__":
    main()
