# olifant-speculative

Memory-based speculative decoding: [Olifant](https://arxiv.org/abs/2510.22317)
(a TiMBL IGTree memory-based language model) as a draft model that predicts the
next token in ~0.2 ms on CPU, paired with a Mistral-7B verifier. Evaluated on
throughput *and* energy per token, with and without a KV cache, on consumer
hardware.

Code and data for the paper:

> Antal van den Bosch. 2026. **Towards Green Text Generation: Memory-Based
> Speculative Decoding.** In *Proceedings of the 19th International Natural
> Language Generation Conference: Long Papers*, pages 472–482. Association for
> Computational Linguistics.
> [PDF](https://2026.inlgmeeting.org/static/proceedings/long/watermarked_pdfs/25.pdf),
> [arXiv:2611.16714](https://arxiv.org/abs/2611.16714).

The follow-up study on session memory, where the text generated so far serves
as draft model, is:

> Antal van den Bosch. 2026. **Text Speeding Itself Up: Recency and Restraint
> in Session-Local Drafting.** [arXiv:2611.19455](https://arxiv.org/abs/2611.19455).

Headline results: a domain-matched Olifant draft model reaches 38.1% acceptance
on EU legal text, giving 2.43× throughput and 2.51× lower energy per token
than plain decoding (uncached verifier). Against a KV-cached verifier, where a
TinyLlama draft model halves throughput and triples energy, Olifant still
yields 1.25× throughput and the lowest energy in the study (93 J per 100
tokens).

## Trained instance bases

The four instance bases from the paper are on the Hugging Face Hub:
[antalvdb/olifant-speculative-ibases](https://huggingface.co/antalvdb/olifant-speculative-ibases)

| Model | Training corpus | Tokens | Size |
|---|---|---|---|
| olifant-fineweb | FineWeb-Edu (1 shard) | 1.089B | 4.2 GB |
| olifant-pubmed | PubMed Summarization train | 536M | 1.1 GB |
| olifant-wikitext | WikiText-103 train | 130M | 547 MB |
| olifant-eurlex | LexGLUE EurLex train | 94M | 138 MB |

All are IGTree (`-a1`), window 4, Mistral-7B-v0.1 SentencePiece tokens, no
class distributions. Download a model directory (ibase + `.wgt` +
`olifant_config.json`) into `models/` and point the benchmark runners at it.

## Setup

```bash
pip install -e ".[dev]"
```

Requires Python >= 3.10 and [TiMBL](https://github.com/LanguageMachines/timbl)
with `timblserver` (`brew install timbl timblserver` on macOS; Debian/Ubuntu
packages exist). The Olifant draft model starts a `timblserver` process and
queries it over a persistent TCP connection; loading a large ibase takes about
a minute, after which queries take well under a millisecond.

## Reproducing the paper

Uncached regime (Section 3.2): local Mistral verifier without KV cache.

```bash
python benchmarks/run_benchmark_true.py \
  --strategies plain ngram neural olifant-fineweb olifant-wikitext \
               olifant-pubmed olifant-eurlex \
  --k 3 5 8 --n-prompts 100 --max-tokens 100 \
  --tasks general_text medical legal \
  --output results/results_nodist.csv
```

KV-cached regime (Section 3.3): same sweep against a cached verifier with the
rejection fast-path.

```bash
python benchmarks/run_benchmark_kv.py ... --output results/results_kv.csv
```

Energy (Section 4): run `powermetrics` in parallel and join, or use the
dedicated grid:

```bash
python benchmarks/measure_energy_full.py            # uncached energy grid
python benchmarks/energy_from_sweep.py              # join cached sweep + power log
```

Figures and tables:

```bash
python scripts/make_figures.py            # paper figures from results CSVs
python scripts/make_appendix_tables.py    # appendix acceptance/MAL tables
python scripts/redundancy_stats.py        # test-domain redundancy statistics
```

The `results/` directory contains the CSVs behind the paper's tables and
figures: `results_nodist.csv` (uncached sweep), `results_kv.csv` (cached
sweep), `energy_full.csv` / `energy_kv.csv` (energy grids),
`results_nodist.references.json` (the greedy outputs all strategies produce),
and `redundancy_stats.csv`.

## Training your own Olifant draft model

**1. Prepare a training corpus**: plain UTF-8 text.

**2. Train:**

```bash
python scripts/train_olifant.py \
  --corpus data/my_corpus.txt \
  --output models/olifant-mycorpus \
  --tokenizer mistralai/Mistral-7B-v0.1 \
  --algorithm a1
```

This tokenizes the corpus with the verifier's tokenizer, applies a 4-token
sliding window, and runs TiMBL to produce `<name>.ibase` plus an
`olifant_config.json` recording tokenizer and window size. Options:

- `--window N` — context window size (default: 4)
- `--algorithm a0` — IB1, pure k-NN, no compression (default)
- `--algorithm a1` — IGTree, ~10× smaller, faster inference (lossy; used in the paper)
- `--algorithm a4` — TRIBL2, hybrid IB1/IGTree
- `--keep-intermediates` — retain the tokenized and windowed files

**3. Run a benchmark with your model:** pass the model directory to the
runners, e.g. `--olifant-fineweb-model models/olifant-mycorpus`.

There is also an earlier Ollama-based runner (`benchmarks/run_benchmark.py`)
that verifies through the Ollama HTTP API instead of a local
transformers model.

## Architecture

| Component | File |
|---|---|
| DraftModel protocol | `src/olifant_speculative/draft_models/base.py` |
| OlifantDraftModel (timblserver client) | `src/olifant_speculative/draft_models/olifant.py` |
| NgramDraftModel (in-session 4-gram) | `src/olifant_speculative/draft_models/ngram.py` |
| NeuralDraftModel (TinyLlama) | `src/olifant_speculative/draft_models/neural.py` |
| Uncached verifier + decoder | `src/olifant_speculative/verifier_local.py`, `decoder_true.py` |
| KV-cached verifier + decoder (rejection fast-path) | `src/olifant_speculative/verifier_local_kv.py`, `decoder_kv.py` |
| Ollama verifier + decoder | `src/olifant_speculative/verifier.py`, `decoder.py` |
| Benchmark runner and metrics | `src/olifant_speculative/benchmark/` |

## Tests

```bash
pytest -m "not integration"       # no Ollama needed
pytest -m integration             # requires ollama serve
```

## License

Apache 2.0 (this repository). TiMBL itself is GPL-licensed and is used as a
separate server process. Mistral-7B-v0.1 and TinyLlama are Apache 2.0;
datasets are used under their respective terms (FineWeb-Edu ODC-By, WikiText
CC BY-SA, PubMed and LexGLUE per their distributions).

## Citation

```bibtex
@inproceedings{vandenbosch2026green,
  author    = {van den Bosch, Antal},
  title     = {Towards Green Text Generation: Memory-Based Speculative Decoding},
  booktitle = {Proceedings of the 19th International Natural Language Generation
               Conference: Long Papers},
  year      = {2026},
  month     = oct,
  pages     = {472--482},
  publisher = {Association for Computational Linguistics},
  url       = {https://2026.inlgmeeting.org/static/proceedings/long/watermarked_pdfs/25.pdf},
  eprint    = {2611.16714},
  archivePrefix = {arXiv}
}

@misc{vandenbosch2026session,
  author    = {van den Bosch, Antal},
  title     = {Text Speeding Itself Up: Recency and Restraint in Session-Local Drafting},
  year      = {2026},
  eprint    = {2611.19455},
  archivePrefix = {arXiv},
  primaryClass = {cs.CL}
}
```

For the Olifant memory-based language models themselves, see
[arXiv:2510.22317](https://arxiv.org/abs/2510.22317).
