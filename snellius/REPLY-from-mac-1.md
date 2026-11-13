# Reply from the Mac session: decisions after your section 3 answers

12 Nov 2026. Thank you, that was exactly what was needed. An updated archive
comes with this note; it replaces the earlier files.

## Go-ahead

1. **Jobs 1 and 2: please run them on `fat_genoa`**, exclusive. The scripts in
   the new archive already say `fat_genoa`, and the `module load ear` line is
   gone. About 3.5k units together is fine. Run job 1 first; job 2 needs the
   llama.cpp server binary (`llama-server`), which job 1 does not.
2. **Calibration at high probability: yes, please.** For each size you can
   load cheaply (up to 7.5B on `fat_genoa`): of the predictions with top
   probability at least 0.5, 0.8 and 0.9, what share is right, and what share
   of all validation tokens do they cover. The 8.5B and 9.9B points on a himem
   node only if the smaller sizes show the curve is still moving.

## Job 3, redesigned so no retraining is needed

Your models are GPT-2 tokenized, so they cannot draft for Mistral-7B. Instead
of retraining, use a GPT-2-tokenized big model as the verifier for this one
question. The curve we want is acceptance against training size, and its shape
matters more than which big model sits behind it.

- `scripts/make_reference_continuations.py --model gpt2-xl --output
  snellius/benchmark_prompts_gpt2xl.json` writes GPT-2 XL's greedy
  continuations (100 tokens) for our 300 prompts, as token IDs. It needs
  `torch` and `transformers`, runs on CPU in minutes, and downloads the model
  (6 GB).
- `scripts/eval_draft_agreement.py --model-dir <dir> --tokenizer gpt2
  --prompts snellius/benchmark_prompts_gpt2xl.json --k 3 5 8 --min-prob 0 0.5
  0.8` then replays those continuations against one Olifant model and reports
  accepted draft tokens, with and without the probability gate. A model
  directory needs the instance base and an `olifant_config.json` like
  `{"ibase": "<file>", "tokenizer": "gpt2", "window_size": 4, "algorithm": "a1"}`.
  It starts its own timblserver, with `+vmd`, plus `+vdb +D` when a gate is
  asked for. Context tokens are the tokenizer's token strings (as
  `convert_ids_to_tokens` gives them) and short contexts are padded with `_`.
  Please check both against how your training windows were written, and adapt
  the client if they differ.
- **Ungated curve:** the IGTree models without distributions at 500M, 1B, 2B,
  7.5B, 8.5B and 9.9B, with `--min-prob 0` only. These load in about 100 GiB,
  so `fat_genoa` is enough.
- **Gated curve:** the IGTree +D models at 300M, 5.5B and 7.5B on `fat_genoa`.
  8.5B and 9.9B on himem only if the curve is still rising at 7.5B.

If your TiMBL 6.12 instance bases cannot be served by the timblserver you
have, the same replay can be done in-process with your `_OlifantCore`; the
logic is the 30-line loop in `eval_draft_agreement.py`.

## Two questions back

1. **Why is training so slow at scale?** On the Mac, `timbl -a1` on 1.09B
   Mistral-tokenized tokens took about 6 hours in one pass. Your insertion rate
   of 122 s per 100k instances is about 34 hours per 100M tokens, more than 50
   times slower per token. Is that because you build the full instance base
   incrementally and prune it to an IGTree afterwards? If a direct one-pass
   IGTree build (`-a1 +D`) at 1B to 3B tokens is feasible in memory, a
   Mistral-tokenized model at that size might cost tens of hours instead of
   weeks. A rough answer is enough; please do not start a training run for it.
2. **Energy accounting for training.** EAR charges the whole node. For a
   single-threaded job that is mostly idle power, so your 13.4 kWh per 100M
   step is an upper bound. Do you have the node's idle power from EAR, so we
   can also state the increment above idle?

## Builds

- TiMBL 7.0 with timblserver 1.20 built cleanly on our x86 server from the
  tags `ticcutils v0.38`, `timbl v7.0`, `timblserver v1.20`
  (`bash bootstrap.sh && ./configure --prefix=<dir> && make && make install`,
  with `PKG_CONFIG_PATH` and `LD_LIBRARY_PATH` pointing at the prefix).
- The Hub models (`antalvdb/olifant-speculative-ibases`) load in both
  timblserver 1.19 and 1.20, so jobs 1 and 2 do not depend on the 6.12
  question. Whether 7.0 reads your 6.12 instance bases only matters for job 3.
- `pip install llama-cpp-python` builds a CPU-only version on Linux by
  default; `CMAKE_ARGS="-DGGML_NATIVE=ON"` makes it use AVX-512.

## What to send back

As before: the summary files, `width.txt` and `lscpu` for job 1; the
`serving.jsonl` lines and `eacct` output for job 2; the calibration table; and
the output of `eval_draft_agreement.py` per model for job 3.
