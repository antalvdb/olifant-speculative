---
license: apache-2.0
language: en
tags:
- speculative-decoding
- memory-based-learning
- timbl
- olifant
- gguf
- llama.cpp
- cpu-inference
datasets:
- HuggingFaceFW/fineweb-edu
- ccdv/pubmed-summarization
- coastalcph/lex_glue
- Salesforce/wikitext
---

# Olifant IGTree models in GGUF, for drafting inside llama.cpp

Olifant is a memory-based language model: a decision tree (a TiMBL IGTree)
that predicts the next token from the last four tokens by lookup, without a
neural network. This repository holds Olifant models converted to GGUF, the
file format of llama.cpp, together with a patch that lets llama.cpp use such a
tree as the **draft model in speculative decoding**: the tree proposes a few
tokens, the large model checks them in one pass and keeps the ones it agrees
with.

These files are **not language models that llama.cpp can run by themselves**.
They are lookup trees that only work as drafters, and only with the patch in
this repository. The patch is not part of llama.cpp.

The original models, for use from Python with TiMBL, are in
[antalvdb/olifant-speculative-ibases](https://huggingface.co/antalvdb/olifant-speculative-ibases).
The method is described in:

> Antal van den Bosch. 2026. **Towards Green Text Generation: Memory-Based
> Speculative Decoding.** In *Proceedings of the 19th International Natural
> Language Generation Conference: Long Papers*, pages 472–482.
> [arXiv:2611.16714](https://arxiv.org/abs/2611.16714).

## Models

| File | Training corpus | Nodes | Size | Counts | Use for |
|---|---|---|---|---|---|
| `olifant-eurlex.gguf` | LexGLUE EurLex train | 13.3M | 266 MB | yes | EU legal text |
| `olifant-eurlex-nodist.gguf` | LexGLUE EurLex train | 13.3M | 159 MB | no | EU legal text |
| `olifant-pubmed.gguf` | PubMed Summarization train | 109.3M | 2.2 GB | yes | medical text |
| `olifant-pubmed-nodist.gguf` | PubMed Summarization train | 109.3M | 1.3 GB | no | medical text |
| `olifant-fineweb-small.gguf` | FineWeb-Edu, small sample | 57.1M | 1.1 GB | yes | general text |
| `olifant-fineweb-nodist.gguf` | FineWeb-Edu, 1 shard | 406.1M | 4.9 GB | no | general text |
| `olifant-wikitext-nodist.gguf` | WikiText-103 train | 51.1M | 614 MB | no | encyclopedic text |

All trees have a context of four tokens and use the vocabulary of
`mistralai/Mistral-7B-v0.1`. The drafter refuses to start when the large
model's vocabulary differs, so these files work with Mistral-7B-v0.1 and
models that share its vocabulary.

**Use a file with counts.** With counts the tree knows how often each
prediction was seen in training, and the drafter can hold back unless a
prediction is reliable (the "gate" below). Without counts there is no gate,
and in our tests drafting without a gate was slower than not drafting at all.
The files without counts are here for completeness and for experiments.

## How to use

Build llama.cpp v1.0.0 with the patch:

```bash
git clone --depth 1 --branch v1.0.0 https://github.com/ggml-org/llama.cpp
cd llama.cpp
git apply /path/to/llama.cpp-v1.0.0-igtree.patch
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j
```

For the development version of llama.cpp, use
`llama.cpp-master-309dc34-igtree.patch` instead: the same change on top of
upstream commit 309dc34 (7 December 2026).

Run the server with a tree as drafter:

```bash
build/bin/llama-server -m mistral-7b-v0.1.Q4_K_M.gguf \
    --spec-igtree-model olifant-eurlex.gguf \
    --spec-igtree-n-max 5 --spec-igtree-p-min 0.8 --spec-igtree-min-count 2
```

| Option | Meaning | Default |
|---|---|---|
| `--spec-igtree-model` | the tree file; switches the drafter on | none |
| `--spec-igtree-n-max` | most tokens drafted per step | 5 |
| `--spec-igtree-p-min` | draft a token only if the tree gives it at least this probability | 0.8 |
| `--spec-igtree-min-count` | and only if it was seen at least this often in training | 2 |

The tree is read into memory when the server starts, which takes about a
second for a file of 2 GB. There is no Python and no TiMBL at run time.

## What to expect

Measured with Mistral-7B-v0.1 in 4 bits (Q4_K_M), 100 prompts per domain, 100
new tokens each, greedy decoding, at most 5 drafted tokens, probability at
least 0.8. Speed is relative to the same server without a drafter.

| Text (tree) | Mac Studio CPU, 8 threads | Mac Studio GPU | x86 server, 16 threads | Share of output drafted |
|---|---|---|---|---|
| Legal (`olifant-eurlex`) | 1.17× to 1.25× | 1.14× | 1.11× to 1.14× | 33% |
| Medical (`olifant-pubmed`) | 1.03× | 1.02× | 1.00× to 1.03× | 11% |
| General (`olifant-fineweb-small`) | 1.02× | 1.00× | 1.01× to 1.02× | 3 to 4% |

- **The gain depends on the text.** On formulaic text that resembles the
  training corpus (EU legislation here) a third of the output is drafted and
  decoding is 11 to 25% faster. On medical and general text the gate lets
  little through and there is no measurable gain.
- **With the gate on, drafting did not slow decoding down** in any of these
  tests. Without the gate it ran at 0.4× to 0.9× of plain decoding.
- **The output is the large model's own greedy text,** but not always
  identical to plain greedy decoding: checking several tokens in one pass
  gives slightly different numbers than checking them one by one, and where
  two candidate tokens are nearly tied the path can differ. With the gate, 56
  to 66 of 100 legal outputs, 80 to 92 of 100 medical outputs and 98 to 99 of
  100 general outputs were identical to plain decoding.
- Plain decoding itself varied by 1 to 3% between the start and the end of a
  run, so differences of a few percent mean nothing.

## Converting your own model

`ibase_to_gguf.py` converts a TiMBL IGTree (`.ibase`, trained with `-a1`, and
with `+D` if you want counts) to this format. It needs `numpy` and
`transformers`, and a model directory with an `olifant_config.json` as in
[antalvdb/olifant-speculative-ibases](https://huggingface.co/antalvdb/olifant-speculative-ibases):

```bash
python ibase_to_gguf.py path/to/olifant-eurlex --output olifant-eurlex.gguf
```

`olifant_igtree.h` is a header-only C++17 reader for the format, the same code
as in the patch, for use outside llama.cpp. Each converted model here was
compared with TiMBL on 1.2 million contexts, a sixth of them with random
tokens, and gave the same predicted token and the same match depth on all of
them.

The reader checks a file when it loads it and refuses one that is damaged:
child offsets out of order or out of range, children not sorted by token, or
a predicted token outside the vocabulary.

## File format

A GGUF version 3 file with `general.architecture = "olifant-igtree"`. The tree
is stored breadth-first in flat 32-bit integer arrays, with the children of a
node contiguous and sorted by token ID, so a lookup is at most four binary
searches.

| Tensor | Length | Content |
|---|---|---|
| `igtree.edge_token` | N | token ID on the edge into the node |
| `igtree.default_token` | N | the node's predicted next token |
| `igtree.child_offset` | N + 1 | index of the node's first child |
| `igtree.default_count` | N | times the predicted token was seen (with counts) |
| `igtree.total_count` | N | training examples at the node (with counts) |

Metadata: `igtree.window_size`, `igtree.feature_order` (the order in which the
context positions are tested, 0 = oldest), `igtree.pad_token_id`,
`igtree.has_counts`, `igtree.node_count`, `igtree.vocab_size`,
`igtree.vocab_hash` (64-bit FNV-1a over the token strings in ID order, each
followed by a newline) and `igtree.tokenizer`.

## Licence

The model files are under Apache 2.0, like the original models. The code in
this repository (`ibase_to_gguf.py`, `olifant_igtree.h` and the patch) is
under the MIT licence, the licence of llama.cpp. The patch was written with
the help of an AI coding assistant.
