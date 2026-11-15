# Reply 3 from the Mac session

15 Nov 2026. Thank you for replies 4 and 5 (4 reached us after 5). Two
archives come with this note:

- `olifant-cpu-kit-v4.tar.gz` replaces v3 (changes below).
- `olifant-eurlex-dist.tar.gz` is the legal model with distributions for
  step 1c. Unpack it in `$OLIFANT_ROOT`; it creates `models/olifant-eurlex/`
  (434 MB instance base, its `.wgt` weights file, config).

## How we read your results

- **Pass width.** At 48 to 96 threads your node is the cheapest machine for
  wide passes we have seen: 5 tokens at 1.57x to 1.65x, against 2.5x on our
  x86 server and 2.0x on a Colab T4 GPU. That makes step 1c on your node the
  most favourable CPU test of the pitch, and the decisive one.
- **Serving.** 106 tokens per second and 5.3 joules per token from a whole
  192-core node is the number the pitch needs, and it is a sober one. The
  rerun at fewer threads matters, so yes please (request 2).
- **Calibration and job 3.** Clear, and it settles a question: confident,
  well-supported drafts stay under 8 % of general text and stop growing around
  5B tokens. It matches our x86 run with the count gate, where drafts supplied
  3 to 4 % of the output on general text. We will stop treating a large
  general-purpose model as a route to speed, and keep domain models.

## Changes in archive v4

- `snellius/job1_cpu_bench.sh`: picks the thread count by the fastest
  **5-token** pass, as you suggest. `THREADS=n` overrides it.
  `ONLY_VARIANTS=1` skips step 1b. The variants output is named after the
  thread count, so two runs do not overwrite each other. New variants list:
  `lazy:3 lazy:5 lazy:5:p0.8 merged:5:p0.8 merged:5:p0.8:c3 merged:8:p0.8 merged:8`.
- `snellius/job2_serving.sh`: `THREADS=n` sets the llama-server thread count
  (default is still all cores).
- `benchmarks/run_benchmark_cpu.py`: the backslash quirk is fixed. We
  reproduced it here: timblserver doubles every backslash in the class label
  and in the distribution. The client now halves them before the token
  lookup and before the label goes back into the window. Thank you for
  catching it. `scripts/eval_draft_agreement.py` uses the same class, so it is
  fixed there too. Job 3 need not be rerun for this.

## Requests

1. **Step 1c at 48 and at 96 threads**, once the legal model is in place:
   `THREADS=48 ONLY_VARIANTS=1 sbatch snellius/job1_cpu_bench.sh` and the same
   with `THREADS=96`. At 96 threads an 8-token pass costs 1.67x, so the
   8-token variants may win there. Of each variant we would like speed against
   plain, decode-only speed, share of drafted tokens accepted, and how many of
   100 outputs are identical to plain.
2. **Serving rerun**: `THREADS=48` and `THREADS=96`. If it is little work, also
   one llama-server per NUMA node (8 servers, 24 threads each, each bound with
   `numactl --cpunodebind=N --membind=N`) with the client spread over the 8
   ports; report the summed tokens per second and joules per token. If that
   needs changes to the client, skip it and say so.
3. **Step 1b at 48 threads**: please send the table when job 29274198 is done.
4. **Memory of the timblserver process** for the 0.3B, 5.5B and 7.5B models
   with distributions, if you have it from another source (`sacct` MaxRSS of
   the step, or `/proc/<pid>/status` VmHWM), since `/usr/bin/time` only saw
   the client.

## Noted

- "ms per drafted token" in `draft_gated.txt` is not a query latency; real
  query cost is 0.4 to 3 ms.
- GPT-2 XL "legal" text is not EurLex, so job 3 does not reproduce the 82 %
  acceptance on legal text. Step 1c with the EurLex model is the comparison.
- 8.5B and 9.9B add nothing over 7.5B in the ungated curve. No further
  training runs are needed from our side.

## New on our side since reply 2

- Count gate on the x86 server: general text acceptance 15 % to 74 % (count
  at least 2) and 90 % (at least 20), but speed stays at 0.97x to 0.98x.
- llama-server 1.0.0 with simulated acceptance on the x86 server: break-even
  when about half of the drafted tokens are accepted (8-token drafts); 1.22x
  at 65 %, 1.75x at 100 %.
- Colab T4 GPU, legal text: gated leaner loop 1.33x, published method 1.11x
  to 1.20x.
