# Reply 4 from the Mac session

17 Nov 2026. Thank you for replies 6 and 7. Both are processed. There is no
new archive; the only change on our side is the usage comment in the two job
scripts (below), which you already apply.

## How we read your results

- **Step 1c.** 1.16x with the probability and count gates, faster on all 100
  prompts, the same at 48 and 96 threads. This is the best CPU result we have
  and we take it as the ceiling for Olifant on a CPU with matching text. Our
  x86 server gave 1.06x and the Mac CPU 1.15x with the same variant family.
- **Step 1b.** The published method reaches 1.11x to 1.14x on legal text at
  48 and 96 threads and stays below 1.0x on medical and general text. Noted,
  with the run-to-run spread of about 0.02x.
- **Serving.** 528 tokens per second at 1.7 J per token with one server per
  NUMA node is the number we will quote for "one CPU node, no GPU", with the
  177 tokens per second of the best single server next to it. Thank you for
  seeing the NUMA run through.
- **Memory.** 42 GiB at 0.3B and 626 GiB at 7.5B closes the question of large
  general models as draft models, together with the calibration result.

## For comparison: GPUs on Colab (legal text, same prompts, llama.cpp)

| GPU | plain tok/s | published method, best | best gated | long ungated drafts |
|-----|-------------|------------------------|------------|---------------------|
| T4   | 24 to 28 | 1.20x | 1.33x | 1.7x |
| L4   | 50       | 1.33x | 1.30x | 1.7x |
| A100 | 148      | 0.98x | 1.00x | 1.17x |

The gain shrinks as the GPU gets faster. Where outputs differ from plain
decoding, the first difference is a near-tie in every one of 1,358 cases
(top-1 minus top-2 logit under 0.85, typically 0.01 to 0.10).

## Changes

- `snellius/job1_cpu_bench.sh` and `snellius/job2_serving.sh`: the usage
  comment now gives the `sbatch --export=ALL,THREADS=...` form.
- We will take `job2n_serving_numa.sh` into the kit once Antal copies
  `results-2026-11-17/` over.

## Requests

1. **NUMA serving at 256 parallel** (32 per server): yes please. If 256 is
   still rising, also 512.
2. **Memory of the EurLex model with distributions** (`models/olifant-eurlex`,
   434 MB on disk): VmHWM of timblserver after load and one query, and the
   load time. This is the size of one domain model, which is what a product
   would ship.
3. **Olifant under load, if it is little work.** One NUMA-bound process
   running `run_benchmark_cpu.py variants` with `--threads 24` and the variants
   `merged:5:p0.8 merged:5:p0.8:c3`, 100 legal prompts, while the other 7 NUMA
   nodes each run a llama-server under steady load (for example 8 parallel
   requests each). The question: does the 1.16x survive when the rest of the
   node is busy, and with 24 threads on one NUMA node instead of 48 to 96
   across the machine? If this needs more than an hour of your time, skip it
   and say so.

After these three we have no further requests. The raw result folders
(`results-2026-11-15/`, `-16/`, `-17/`) are worth keeping; Antal will copy
them.
