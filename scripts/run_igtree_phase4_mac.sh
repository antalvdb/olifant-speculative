#!/bin/bash
# Phases 1, 2 and 4 of the llama.cpp integration on the Mac, in one go:
# convert the published models, check the reader against TiMBL, then time the
# native igtree drafter and, on the same day, the Python harness.
#
#   bash scripts/run_igtree_phase4_mac.sh [workdir for temporary files]
set -u
cd "$(dirname "$0")/.."
PY=/Users/antalb/opt/miniconda3/envs/ml3.12/bin/python
WORK=${1:-/tmp/igtree-check}
LOG=logs/igtree_phase4-$(date +%Y%m%d).log
GGUF=$(find ~/.cache/huggingface/hub/models--TheBloke--Mistral-7B-v0.1-GGUF -name "*Q4_K_M.gguf" | head -1)
SERVER=../llama.cpp/build/bin/llama-server
mkdir -p models/gguf "$WORK"

# The converter needs about 125 bytes of memory per node. The medical model
# with probabilities and the general model (465 million nodes) do not fit in
# 32 GB; convert those on a larger machine.

echo "$(date) start" >> "$LOG"
for m in olifant-eurlex olifant-eurlex-nodist olifant-wikitext-nodist olifant-pubmed-nodist; do
  if [ ! -s models/gguf/$m.gguf ]; then
    /usr/bin/time -l $PY scripts/ibase_to_gguf.py models/$m --output models/gguf/$m.gguf 2>&1 \
      | grep -E "ibase:|\{|rror|maximum resident" >> "$LOG"
  fi
done
echo "$(date) conversions done" >> "$LOG"

TEXTS="models/olifant-eurlex/eurlex_train.txt models/olifant-pubmed/pubmed_train.txt models/olifant-wikitext-nodist/wikitext103_train.txt"
for m in olifant-eurlex olifant-eurlex-nodist olifant-wikitext-nodist olifant-pubmed-nodist; do
  [ -s models/gguf/$m.gguf ] || continue
  echo "--- check $m" >> "$LOG"
  $PY -u scripts/check_igtree_reader.py models/$m models/gguf/$m.gguf --texts $TEXTS \
    --windows 1000000 --random 200000 --count-sample 50000 --workdir "$WORK/$m" 2>&1 | grep -v -i warn | cut -c1-300 >> "$LOG"
  rm -rf "$WORK/$m"
done
echo "$(date) checks done" >> "$LOG"

$PY benchmarks/run_llamaserver_igtree.py --server $SERVER --model "$GGUF" --igtree models/gguf/olifant-eurlex.gguf \
  --tasks legal --n-prompts 100 --gpu-layers 0 --threads 8 \
  --configs plain igtree:n5:p0.8:c3 igtree:n5:p0.8:c2 igtree:n8:p0.8:c3 igtree:n5:p0:c0 plain:again \
  --output results/results_llamaserver_igtree_mac_cpu_legal.csv >> "$LOG" 2>&1
echo "$(date) native CPU benchmark done" >> "$LOG"

.venv-cpu/bin/python benchmarks/run_benchmark_cpu.py variants --threads 8 --tasks legal --n-prompts 100 \
  --prompts-file snellius/benchmark_prompts.json --dist-model models/olifant-eurlex \
  --variants merged:5:p0.8:c3 lazy:5 \
  --output results/results_cpu_variants_mac_legal_$(date +%Y%m%d).csv >> "$LOG" 2>&1
echo "$(date) Python harness done" >> "$LOG"

$PY benchmarks/run_llamaserver_igtree.py --server $SERVER --model "$GGUF" --igtree models/gguf/olifant-eurlex.gguf \
  --tasks legal --n-prompts 100 --gpu-layers 99 \
  --configs plain igtree:n5:p0.8:c3 igtree:n8:p0:c0 \
  --output results/results_llamaserver_igtree_mac_gpu_legal.csv >> "$LOG" 2>&1
echo "$(date) native GPU benchmark done" >> "$LOG"
