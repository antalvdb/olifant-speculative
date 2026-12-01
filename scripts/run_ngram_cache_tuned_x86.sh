#!/bin/bash
# llama.cpp v1.0.0 ngram-cache against the igtree drafter on legal text:
# as shipped, and with its compile-time constants tuned (test build in
# llama.cpp-ngram, constants read from the environment).
cd /root/olifant-cpu
LOG=logs/ngram_cache_tuned_x86.log
until grep -q BUILD_EXIT logs/ngram_build.log; do sleep 20; done
grep BUILD_EXIT logs/ngram_build.log >> $LOG
GGUF=$(ls ~/.cache/huggingface/hub/models--TheBloke--Mistral-7B-v0.1-GGUF/snapshots/*/mistral-7b-v0.1.Q4_K_M.gguf | head -1)
STOCK=llama.cpp-v1/build/bin/llama-server
TEST=llama.cpp-ngram/build/bin/llama-server
LCS2=models/eurlex_train.lcs
LCS4=models/eurlex_train.4gram.lcs
if [ ! -s $LCS4 ]; then
  NGRAM_STATIC=4 /usr/bin/time -v llama.cpp-ngram/build/bin/llama-lookup-create -m "$GGUF" -ngl 0 -f models/eurlex_train.txt -lcs $LCS4 > logs/lookup_create_4gram.log 2>&1
fi
ls -la $LCS2 $LCS4 >> $LOG
grep -E "Maximum resident|Elapsed" logs/lookup_create_4gram.log >> $LOG
GATE="NGRAM_N_DRAFT=5 NGRAM_STATIC_MIN_PCT=80 NGRAM_STATIC_MIN_COUNT=3"
echo "$(date) start; load $(cut -d" " -f1-3 /proc/loadavg)" >> $LOG
venv/bin/python benchmarks/run_llamaserver_igtree.py --server llama.cpp-igtree/build/bin/llama-server --model "$GGUF" \
  --igtree models/gguf/olifant-eurlex.gguf --tasks legal --n-prompts 100 --gpu-layers 0 --threads 16 \
  --variant ngram-stock        $STOCK "--spec-type ngram-cache -lcs $LCS2" \
  --variant ngram-stock-nostatic $STOCK "--spec-type ngram-cache" \
  --variant ngram-2-gate       $TEST "$GATE --spec-type ngram-cache -lcs $LCS2" \
  --variant ngram-2-gate-static $TEST "$GATE NGRAM_NO_CONTEXT=1 --spec-type ngram-cache -lcs $LCS2" \
  --variant ngram-4-gate       $TEST "$GATE NGRAM_STATIC=4 --spec-type ngram-cache -lcs $LCS4" \
  --variant ngram-4-gate-static $TEST "$GATE NGRAM_STATIC=4 NGRAM_NO_CONTEXT=1 --spec-type ngram-cache -lcs $LCS4" \
  --configs plain ngram-stock ngram-stock-nostatic ngram-2-gate ngram-2-gate-static ngram-4-gate ngram-4-gate-static igtree:n5:p0.8:c3 igtree:n5:p0.8:c2 plain:again \
  --output results/results_ngram_cache_tuned_x86_legal.csv >> $LOG 2>&1
echo "$(date) done; load $(cut -d" " -f1-3 /proc/loadavg)" >> $LOG
