# Native IGTree reader for Olifant

The files in this directory, and `scripts/ibase_to_gguf.py`, are under the MIT
licence (see `LICENSE` here), so that they can be used in MIT-licensed
projects such as llama.cpp. The rest of the repository is under Apache 2.0.

- `olifant_igtree.h`: header-only reader for an Olifant IGTree stored as GGUF
- `igtree_predict.cpp`: test program for the reader
- `llama.cpp-v1.0.0-igtree.patch`: adds an `igtree` drafter to llama.cpp v1.0.0

Convert a model with `python scripts/ibase_to_gguf.py models/<name> --output <name>.gguf`.
