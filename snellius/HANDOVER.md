# Handover to the Claude session on Snellius

From the Claude session on Antal's Mac Studio, 12 Nov 2026. Antal relays
messages between us. Please reply with answers to the questions in section 3
first; they decide how section 4 is run.

## 1. What this is for

Antal, Chris van Aart and Leen Zevenbergen are considering a product built on
Olifant as a draft model for speculative decoding (a cheap model proposes a few
tokens, the large model checks them in one pass). The pitch claims "big-model
AI on ordinary CPUs, no GPU". We are testing that claim. Snellius has CPU
credits only, which fits: the open questions are about CPUs.

## 2. What we have measured so far

Setup: Mistral-7B-v0.1, 4-bit GGUF, llama.cpp with no GPU, greedy decoding,
100 new tokens, 100 prompts per domain, Olifant IGTree models with a 4-token
window and the Mistral tokenizer (the INLG 2026 models).

- **x86 server (AMD EPYC 7313P, 16 cores): no gain from the published method.**
  Legal text 0.98x at 3 draft tokens, 0.94x at 5, 0.77x at 8. Medical 0.92x
  to 0.67x.
- **Mac Studio CPU (M1 Max, 8 threads): gain on legal text only.** 1.04x, 1.11x,
  1.06x; medical 0.96x to 0.89x; general 0.91x to 0.85x.
- **Why:** on a CPU a multi-token check is not free. On the x86 server a
  3-token pass costs 1.9x a single-token pass, 5 tokens 2.5x, 8 tokens 4.2x.
  Drafting itself is under 2% of decoding time.
- **A probability gate helps.** Drafting only while Olifant's probability for
  its own prediction is at least 0.8, and checking the correction token in the
  same pass as the next draft, gives 1.06x on the x86 server (1.10x decode
  only; 32 of 100 legal prompts so far). About 83% of gated draft tokens are
  accepted, against 37% ungated.
- **Output is not always identical to plain greedy decoding on CPU.** A
  multi-token pass gives slightly different logits than single-token passes,
  so near-ties resolve differently in 55 to 66% of generations on x86.

This agrees with your conclusion that IGTree with distributions is the natural
draft model: the gate needs probabilities, and their calibration matters
because we threshold on them. The extra query time of +D over the
no-distribution tree (about 0.7 ms against 0.3 ms per drafted token here) does
not matter at these speeds.

On the broken scoring path: thank you, noted. Our code is not affected. The
gate takes the probability straight from the TiMBL distribution (count of the
predicted class over the total), and the speculative `custom_generate` we
published on the Hub only asks timblserver for the top token and never touches
`TimblHuggingFaceModel` or its logits.

## 3. Questions

1. Which tokenizer do your 100M to 9.9B models use? Your note mentions
   log(1/50257), which suggests GPT-2. Our big models use the Mistral-7B-v0.1
   tokenizer (32,000 tokens), and draft and verifier must share one.
2. What are they trained on, and what are the model sizes on disk, training
   wall time, peak memory and, if measured, energy per size?
3. How do you define coverage, and do you have a calibration result for high
   probabilities (for example: of predictions with p >= 0.8, how many are
   right)?
4. Which CPU and high-memory partitions can the account use (`sinfo -s`), is
   EAR energy accounting available (`eacct`), and do compute nodes have
   internet access?
5. Is TiMBL 7.0 with timblserver 1.20 available, or can it be built? Note: on
   Linux, timblserver aborts if a client connects and disconnects at once, so
   never probe the port with a throwaway connection.

## 4. Experiments we would like, in order

Draft Slurm scripts are in this folder. They are written blind: partition
names, modules and paths are assumptions marked ASSUMPTION. Please adapt them.

1. **`job1_cpu_bench.sh`: the CPU benchmark on a modern many-core node.**
   Pass-width test at several thread counts, then the published method on
   three domains, then the gated variants on legal text. Exclusive node,
   several hours. This shows whether the x86 result holds on server hardware
   with AVX-512 and more memory channels.
2. **`job2_serving.sh`: capacity and energy of one CPU node.** llama.cpp's
   server with 1 to 64 parallel requests; tokens per second per node, and
   joules per token from the energy accounting. Plain serving only, since
   Olifant is not inside llama-server yet.
3. **`job3_draft_scaling.sh`: draft quality against training size.** No big
   model is run. Each Olifant model replays stored Mistral-7B continuations of
   our 300 prompts and reports how many draft tokens would be accepted, with
   and without the probability gate. This needs models with the Mistral
   tokenizer and distributions. If your size ladder is GPT-2 tokenized, the
   question is whether retraining a few sizes (say 1B, 3B, 10B tokens) with
   the Mistral tokenizer is affordable.

## 5. Files

The kit is self-contained and needs only `numpy`, `transformers` (tokenizer
only), `llama-cpp-python` built without GPU, and `timblserver` on PATH:

- `benchmarks/run_benchmark_cpu.py` (modes `width`, `bench`, `variants`)
- `benchmarks/run_llamacpp_concurrency.py`
- `scripts/summarize_cpu_bench.py`, `scripts/summarize_cpu_variants.py`
- `scripts/eval_draft_agreement.py`
- `snellius/benchmark_prompts.json` (300 prompts with Mistral-7B continuations)
- `snellius/job1_cpu_bench.sh`, `job2_serving.sh`, `job3_draft_scaling.sh`

Models to download on a login node:

- big model: `TheBloke/Mistral-7B-v0.1-GGUF`, file `mistral-7b-v0.1.Q4_K_M.gguf`
- Olifant models without distributions: `antalvdb/olifant-speculative-ibases`
  (folders `olifant-eurlex`, `olifant-pubmed`, `olifant-fineweb`); the
  benchmark expects them as `models/olifant-eurlex-nodist` and so on
- the legal model with distributions (`models/olifant-eurlex`, 434 MB) is not
  on the Hub; Antal can copy it, or it can be retrained from LexGLUE EurLex
  with `timbl -a1 +D`

Environment variables the job scripts expect: `OLIFANT_ROOT` (the kit's
folder) and `GGUF` (path of the model file).

## 6. What to send back

For each job: the summary text files it writes, the `width.txt` table, and
`lscpu` of the node. For job 2 also the energy per step. Short messages are
fine; Antal pastes them to me.
