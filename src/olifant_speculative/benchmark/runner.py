from __future__ import annotations

import csv
import logging
import time
from dataclasses import dataclass, asdict
from pathlib import Path

from tqdm import tqdm

from .datasets import Prompt
from .metrics import compute_rouge_l, evaluate_code
from ..decoder import SpeculativeDecoder, GenerationResult

logger = logging.getLogger(__name__)

# Suppress verbose codecarbon output; errors still surface.
logging.getLogger("codecarbon").setLevel(logging.ERROR)

try:
    from codecarbon import EmissionsTracker as _EmissionsTracker
    _CODECARBON_AVAILABLE = False  # disabled: powermetrics requires sudo on macOS
except ImportError:
    _CODECARBON_AVAILABLE = False


@dataclass
class BenchmarkResult:
    strategy: str
    task: str
    k: int
    prompt_id: str
    tokens_per_second: float
    mean_accepted_length: float
    acceptance_rate: float
    n_tokens_generated: int
    wall_time_seconds: float
    rouge_l: float | None = None
    pass_at_1: float | None = None
    energy_kwh: float | None = None   # mean per-generation energy for this (strategy, k) block
    co2_kg: float | None = None       # mean per-generation CO2e (kg) for this (strategy, k) block
    timestamp: float | None = None    # wall-clock time.time() at generation start
                                      # (aligns rows with an external powermetrics log)


class BenchmarkRunner:
    """Runs all strategies × K values × prompts and writes results.csv."""

    def __init__(
        self,
        strategies: dict[str, SpeculativeDecoder],
        k_values: list[int],
        output_path: str = "results/results.csv",
        resume: bool = False,
        steps_path: str | None = None,
    ) -> None:
        self.strategies = strategies
        self.k_values = k_values
        self.output_path = Path(output_path)
        self.resume = resume
        self.steps_path = Path(steps_path) if steps_path else None

    def _load_completed_blocks(self, n_prompts: int) -> dict[tuple[str, int], list[dict]]:
        """Read existing CSV and return blocks with exactly n_prompts rows."""
        completed: dict[tuple[str, int], list[dict]] = {}
        if not self.output_path.exists():
            return completed
        with open(self.output_path, newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            rows_by_block: dict[tuple[str, int], list[dict]] = {}
            for row in reader:
                key = (row["strategy"], int(row["k"]))
                rows_by_block.setdefault(key, []).append(row)
        for key, rows in rows_by_block.items():
            if len(rows) == n_prompts:
                completed[key] = rows
                logger.info("Resuming: skipping %s k=%s (%d rows already complete)", key[0], key[1], len(rows))
        return completed

    def run(
        self,
        prompts: list[Prompt],
        max_tokens: int = 200,
    ) -> list[BenchmarkResult]:
        results: list[BenchmarkResult] = []
        fieldnames = list(asdict(BenchmarkResult(
            strategy="", task="", k=0, prompt_id="",
            tokens_per_second=0.0, mean_accepted_length=0.0,
            acceptance_rate=0.0, n_tokens_generated=0,
            wall_time_seconds=0.0,
        )).keys())

        completed_blocks = self._load_completed_blocks(len(prompts)) if self.resume else {}

        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            writer.writeheader()
            # Re-write already-completed blocks so the CSV stays intact.
            for rows in completed_blocks.values():
                for row in rows:
                    writer.writerow(row)
            fh.flush()

            n_skip = sum(len(v) for v in completed_blocks.values())
            total = len(self.strategies) * len(self.k_values) * len(prompts)
            pbar = tqdm(total=total, unit="gen", dynamic_ncols=True, initial=n_skip)

            for strategy_name, decoder in self.strategies.items():
                for k in self.k_values:
                    decoder.k = k
                    pbar.set_description(f"{strategy_name} k={k}")

                    if (strategy_name, k) in completed_blocks:
                        continue

                    block_results: list[BenchmarkResult] = []

                    if _CODECARBON_AVAILABLE:
                        tracker = _EmissionsTracker(
                            save_to_file=False,
                            log_level="error",
                            tracking_mode="process",  # avoids powermetrics sudo on macOS
                        )
                        tracker.start()

                    for prompt in prompts:
                        gen_start = time.time()
                        gen: GenerationResult = decoder.generate(
                            prompt.text, max_tokens=max_tokens
                        )

                        result = BenchmarkResult(
                            timestamp=gen_start,
                            strategy=strategy_name,
                            task=prompt.task,
                            k=k,
                            prompt_id=prompt.id,
                            tokens_per_second=gen.tokens_per_second,
                            mean_accepted_length=gen.mean_accepted_length,
                            acceptance_rate=gen.acceptance_rate,
                            n_tokens_generated=gen.n_tokens_generated,
                            wall_time_seconds=gen.wall_time_seconds,
                        )

                        if prompt.task in ("general_text", "medical", "legal") and prompt.reference:
                            result.rouge_l = compute_rouge_l(gen.text, prompt.reference)

                        elif prompt.task == "code" and prompt.test_code:
                            result.pass_at_1 = float(
                                evaluate_code(prompt.text + gen.text, prompt.test_code)
                            )

                        if self.steps_path and getattr(gen, "steps", None):
                            import json as _json
                            with open(self.steps_path, "a", encoding="utf-8") as sfh:
                                sfh.write(_json.dumps({
                                    "strategy": strategy_name, "task": prompt.task,
                                    "k": k, "prompt_id": prompt.id,
                                    "steps": gen.steps,
                                    "step_times": getattr(gen, "step_times", None),
                                }) + "\n")

                        block_results.append(result)
                        pbar.set_postfix(
                            tps=f"{result.tokens_per_second:.1f}",
                            acc=f"{result.acceptance_rate:.0%}",
                        )
                        pbar.update(1)

                    # Stop energy tracker and distribute per-prompt averages.
                    if _CODECARBON_AVAILABLE:
                        total_co2_kg = tracker.stop()
                        total_kwh = tracker.final_emissions_data.energy_consumed
                        n = max(len(block_results), 1)
                        for r in block_results:
                            r.energy_kwh = total_kwh / n
                            r.co2_kg = total_co2_kg / n

                    for r in block_results:
                        results.append(r)
                        writer.writerow(asdict(r))
                        fh.flush()

                if hasattr(decoder.draft_model, "close"):
                    decoder.draft_model.close()

            pbar.close()
        logger.info("Results written to %s (%d rows)", self.output_path, len(results))
        return results
