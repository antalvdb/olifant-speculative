#!/bin/bash
# Phase 0b of the llama.cpp integration plan: speed of llama-server v1.0.0 as
# a function of draft acceptance. The built-in n-gram drafter (static table
# from the EurLex training text) proposes the drafts; --spec-synth-rates
# replaces the check by a coin flip with per-token acceptance p, so the
# output is not valid text and only the timing counts.
cd /root/olifant-cpu || exit 1
LOG=logs/phase0b.log
BIN=llama.cpp-v1/build/bin/llama-server
GGUF=$(ls ~/.cache/huggingface/hub/models--TheBloke--Mistral-7B-v0.1-GGUF/snapshots/*/mistral-7b-v0.1.Q4_K_M.gguf | head -1)
CACHE=models/eurlex_train.lcs
N=${N:-60}
echo "$(date) phase 0b start: $($BIN --version 2>&1 | head -1)" >> $LOG
COMMON="-m $GGUF -ngl 0 -t 16 -tb 16 -c 1024 --host 127.0.0.1 --no-webui --parallel 1"
SPEC="--spec-type ngram-cache -lcs $CACHE"
rates() { python3 -c "p=$1; print(','.join(f'{p**i:.6f}' for i in range(1,9)))"; }   # 8 = this drafter's maximum draft length
PIDS=""; SERVERS=""; port=8121
start() {  # name, extra args
  $BIN $COMMON --port $port $2 > logs/phase0b_server_$1.log 2>&1 &
  PIDS="$PIDS $!"; SERVERS="$SERVERS $1=http://127.0.0.1:$port"; port=$((port + 1))
}
start plain ""
start ngram "$SPEC"
for p in 0 0.25 0.5 0.75 0.9 1; do start synth$p "$SPEC --spec-synth-rates $(rates $p)"; done
for pt in $(seq 8121 $((port - 1))); do
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:$pt/health > /dev/null && break; sleep 2; done
done
venv/bin/python benchmarks/run_llamacpp_server_bench.py --task legal --n-prompts $N \
  --servers $SERVERS --output results/results_phase0b_synth_x86.csv >> $LOG 2>&1
kill $PIDS
echo "$(date) phase 0b done" >> $LOG
