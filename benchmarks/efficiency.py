"""Efficiency benchmark for OlifantAttention paper.

Measures tokens/sec and peak RAM for each system at prompt lengths
{32, 64, 128} tokens, N=10 runs each. Writes results to a CSV.

Usage:
    python benchmarks/efficiency.py \\
        --ibase path/to/olifant.ibase \\
        --vocab path/to/olifant.vocab \\
        --kenlm path/to/wikitext103.klm \\
        --mistral path/to/mistral-wikitext-finetuned \\
        --corpus data/wikitext103_test.txt \\
        --output results/efficiency.csv
"""
import argparse
import csv
import os
import time


PROMPT_LENGTHS = [32, 64, 128]
N_RUNS = 10
GENERATE_TOKENS = 50  # tokens to generate per run


def measure(fn, n_runs: int) -> tuple[float, float]:
    """Run fn() n_runs times; return (mean_tokens_per_sec, peak_ram_delta_mb)."""
    import psutil
    times = []
    peak_ram = 0.0
    process = psutil.Process(os.getpid())

    for _ in range(n_runs):
        ram_before = process.memory_info().rss / 1024 / 1024
        t0 = time.perf_counter()
        fn()
        t1 = time.perf_counter()
        ram_after = process.memory_info().rss / 1024 / 1024
        times.append(t1 - t0)
        peak_ram = max(peak_ram, ram_after - ram_before)

    mean_sec = sum(times) / len(times)
    tokens_per_sec = GENERATE_TOKENS / mean_sec
    return tokens_per_sec, peak_ram


def main():
    parser = argparse.ArgumentParser(description="Efficiency benchmark for OlifantAttention paper")
    parser.add_argument("--ibase", required=True)
    parser.add_argument("--vocab", required=True)
    parser.add_argument("--kenlm", help="KenLM model file. Omit to skip.")
    parser.add_argument("--mistral", help="MLX Mistral model path. Omit to skip.")
    parser.add_argument("--corpus", required=True, help="Corpus for prompts")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    with open(args.vocab) as f:
        vocab = [line.strip() for line in f if line.strip()]

    with open(args.corpus) as f:
        lines = [line.strip().split() for line in f if line.strip()]
    prompts = {L: " ".join(lines[0][:L]) for L in PROMPT_LENGTHS}

    rows = []

    # OlifantAttention
    from olifant.attention import OlifantAttention
    olifant_model = OlifantAttention(timbl_model_path=args.ibase, vocab=vocab)
    for L in PROMPT_LENGTHS:
        def run_olifant(prompt=prompts[L]):
            olifant_model.reset_memories()
            olifant_model.generate(prompt, max_tokens=GENERATE_TOKENS)

        tps, ram = measure(run_olifant, N_RUNS)
        rows.append({"system": "OlifantAttention", "prompt_len": L, "tokens_per_sec": tps, "peak_ram_mb": ram})
        print(f"OlifantAttention prompt={L}: {tps:.1f} tok/s, {ram:.1f} MB")

    # KenLM (next-token prediction loop)
    if args.kenlm:
        import kenlm
        from benchmarks.adapters.kenlm_adapter import KenLMAdapter
        kenlm_adapter = KenLMAdapter(kenlm.Model(args.kenlm), vocab)
        for L in PROMPT_LENGTHS:
            prompt_tokens = lines[0][:L]
            continuation = lines[0][L:L + GENERATE_TOKENS] or vocab[:GENERATE_TOKENS]

            def run_kenlm(tokens=prompt_tokens + continuation):
                kenlm_adapter.evaluate([tokens])

            tps, ram = measure(run_kenlm, N_RUNS)
            rows.append({"system": "KenLM", "prompt_len": L, "tokens_per_sec": tps, "peak_ram_mb": ram})
            print(f"KenLM prompt={L}: {tps:.1f} tok/s, {ram:.1f} MB")

    # Mistral MLX
    if args.mistral:
        from mlx_lm import load as mlx_load, generate as mlx_generate
        mlx_model, mlx_tokenizer = mlx_load(args.mistral)
        for L in PROMPT_LENGTHS:
            prompt_str = prompts[L]

            def run_mistral(prompt=prompt_str):
                mlx_generate(mlx_model, mlx_tokenizer, prompt=prompt, max_tokens=GENERATE_TOKENS, verbose=False)

            tps, ram = measure(run_mistral, N_RUNS)
            rows.append({"system": "Mistral-7B", "prompt_len": L, "tokens_per_sec": tps, "peak_ram_mb": ram})
            print(f"Mistral-7B prompt={L}: {tps:.1f} tok/s, {ram:.1f} MB")

    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nResults written to {args.output}")


if __name__ == "__main__":
    main()
