#!/bin/bash
# Phase 0 of the llama.cpp integration plan: llama.cpp's own static n-gram
# drafter (ngram-cache, built from the EurLex training text) against plain
# decoding, on the legal benchmark prompts. Waits for the other queues.
cd /root/olifant-cpu || exit 1
LOG=logs/phase0.log
while pgrep -f "[r]un_cpu_followups_x86.sh|[r]un_general_after_followups.sh" > /dev/null; do sleep 60; done
echo "$(date) phase 0 start" >> $LOG
GGUF=$(ls ~/.cache/huggingface/hub/models--TheBloke--Mistral-7B-v0.1-GGUF/snapshots/*/mistral-7b-v0.1.Q4_K_M.gguf | head -1)

if [ ! -x llama.cpp/build/bin/llama-server ]; then
  venv/bin/pip install cmake >> $LOG 2>&1
  [ -d llama.cpp ] || git clone -q --depth 1 https://github.com/ggml-org/llama.cpp >> $LOG 2>&1
  (cd llama.cpp && git log -1 --format='llama.cpp commit %H %cI' >> ../$LOG \
     && ../venv/bin/cmake -B build -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DLLAMA_CURL=OFF >> ../$LOG 2>&1 \
     && ../venv/bin/cmake --build build -j 16 --target llama-server llama-lookup-create >> ../$LOG 2>&1)
fi
BIN=llama.cpp/build/bin
[ -x $BIN/llama-server ] && [ -x $BIN/llama-lookup-create ] || { echo "build failed" >> $LOG; exit 1; }

CORPUS=models/eurlex_train.txt
CACHE=models/eurlex_train.lcs
if [ ! -s $CACHE ]; then
  /usr/bin/time -v $BIN/llama-lookup-create -m "$GGUF" -ngl 0 -f $CORPUS -lcs $CACHE >> $LOG 2>&1
fi
[ -s $CACHE ] || { echo "cache creation failed" >> $LOG; exit 1; }
ls -la $CACHE >> $LOG

COMMON="-m $GGUF -ngl 0 -t 16 -tb 16 -c 1024 --host 127.0.0.1 --no-webui --parallel 1"
$BIN/llama-server $COMMON --port 8101 > logs/phase0_server_plain.log 2>&1 &
P1=$!
$BIN/llama-server $COMMON --port 8102 --spec-type ngram-cache -lcs $CACHE --spec-draft-n-max 3 > logs/phase0_server_ngram3.log 2>&1 &
P2=$!
$BIN/llama-server $COMMON --port 8103 --spec-type ngram-cache -lcs $CACHE --spec-draft-n-max 5 > logs/phase0_server_ngram5.log 2>&1 &
P3=$!
for port in 8101 8102 8103; do
  for i in $(seq 1 120); do curl -sf http://127.0.0.1:$port/health > /dev/null && break; sleep 2; done
done
venv/bin/python benchmarks/run_llamacpp_server_bench.py --task legal --n-prompts 100 \
  --servers plain=http://127.0.0.1:8101 ngram3=http://127.0.0.1:8102 ngram5=http://127.0.0.1:8103 \
  --output results/results_phase0_ngram_cache_x86.csv >> $LOG 2>&1
kill $P1 $P2 $P3
echo "$(date) phase 0 done" >> $LOG
