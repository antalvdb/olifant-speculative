#!/bin/bash
# Phase 4 of the llama.cpp integration, medical and general text on the Mac:
# convert the two models that store probabilities, check the reader against
# TiMBL, then time the native igtree drafter on CPU and GPU and, on the same
# day, the Python harness on CPU.
#
#   caffeinate -i bash scripts/run_igtree_phase4_domains_mac.sh [workdir for temporary files]
set -u
cd "$(dirname "$0")/.."
PY=/Users/antalb/opt/miniconda3/envs/ml3.12/bin/python
WORK=${1:-/tmp/igtree-check}
D=$(date +%Y%m%d)
LOG=logs/igtree_phase4_domains-$D.log
GGUF=$(find ~/.cache/huggingface/hub/models--TheBloke--Mistral-7B-v0.1-GGUF -name "*Q4_K_M.gguf" | head -1)
SERVER=../llama.cpp/build/bin/llama-server
mkdir -p models/gguf "$WORK" logs

# WAIT_IDLE=1: start only after the 1-minute load has stayed under 2 for ten minutes
if [ -n "${WAIT_IDLE:-}" ]; then
  n=0
  while [ $n -lt 10 ]; do
    if [ "$(sysctl -n vm.loadavg | awk '{print ($2 < 2.0)}')" = 1 ]; then n=$((n+1)); else n=0; fi
    sleep 60
  done
fi
echo "$(date) start" >> "$LOG"
for m in olifant-mistral olifant-pubmed; do
  if [ ! -s models/gguf/$m.gguf ]; then
    /usr/bin/time -l $PY scripts/ibase_to_gguf.py models/$m --output models/gguf/$m.gguf 2>&1 \
      | grep -E "ibase:|\{|rror|maximum resident" >> "$LOG"
  fi
done
echo "$(date) conversions done" >> "$LOG"

TEXTS="models/olifant-eurlex/eurlex_train.txt models/olifant-pubmed/pubmed_train.txt models/olifant-wikitext-nodist/wikitext103_train.txt"
for m in olifant-mistral olifant-pubmed; do
  [ -z "${SKIP_CHECK:-}" ] || continue   # SKIP_CHECK=1: timing only
  [ -s models/gguf/$m.gguf ] || continue
  echo "--- check $m" >> "$LOG"
  $PY -u scripts/check_igtree_reader.py models/$m models/gguf/$m.gguf --texts $TEXTS \
    --windows 1000000 --random 200000 --count-sample 5000 --workdir "$WORK/$m" 2>&1 | grep -v -i warn | cut -c1-300 >> "$LOG"
  rm -rf "$WORK/$m"
done
echo "$(date) checks done" >> "$LOG"

bench() {   # task, model name
  [ -s models/gguf/$2.gguf ] || { echo "no GGUF for $2, skipping $1" >> "$LOG"; return; }
  echo "--- $1 CPU" >> "$LOG"
  $PY benchmarks/run_llamaserver_igtree.py --server $SERVER --model "$GGUF" --igtree models/gguf/$2.gguf \
    --tasks $1 --n-prompts 100 --gpu-layers 0 --threads 8 \
    --configs plain igtree:n5:p0.8:c3 igtree:n5:p0.8:c2 igtree:n5:p0:c0 plain:again \
    --output results/results_llamaserver_igtree_mac_cpu_$1.csv >> "$LOG" 2>&1
  echo "--- $1 GPU" >> "$LOG"
  $PY benchmarks/run_llamaserver_igtree.py --server $SERVER --model "$GGUF" --igtree models/gguf/$2.gguf \
    --tasks $1 --n-prompts 100 --gpu-layers 99 \
    --configs plain igtree:n5:p0.8:c3 igtree:n5:p0.8:c2 plain:again \
    --output results/results_llamaserver_igtree_mac_gpu_$1.csv >> "$LOG" 2>&1
  echo "$(date) native $1 done" >> "$LOG"
}
bench medical olifant-pubmed
bench general_text olifant-mistral

harness() {   # task, extra model arguments
  local out=results/results_cpu_variants_mac_$1_$D.csv
  rm -f "$out"
  .venv-cpu/bin/python benchmarks/run_benchmark_cpu.py variants --threads 8 --tasks $1 --n-prompts 100 \
    --prompts-file snellius/benchmark_prompts.json ${@:2} \
    --variants merged:5:p0.8:c3 merged:5:p0.8:c2 --output "$out" >> "$LOG" 2>&1
  echo "--- Python harness $1" >> "$LOG"
  .venv-cpu/bin/python scripts/summarize_cpu_variants.py "$out" >> "$LOG" 2>&1
  echo "$(date) harness $1 done" >> "$LOG"
}
harness medical --dist-model models/olifant-pubmed
harness general_text --model models/olifant-mistral --dist-model models/olifant-mistral
echo "$(date) all done" >> "$LOG"
