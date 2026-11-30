#!/bin/bash
# Rerun of the three-times gate on medical and general text with the reader
# that preloads the tree (the first run measured a cold disk).
cd /root/olifant-cpu
LOG=logs/igtree_phase4_x86.log
GGUF=$(ls ~/.cache/huggingface/hub/models--TheBloke--Mistral-7B-v0.1-GGUF/snapshots/*/mistral-7b-v0.1.Q4_K_M.gguf | head -1)
(cd llama.cpp-igtree && ../venv/bin/cmake --build build -j 12 --target llama-server > ../logs/igtree_build2.log 2>&1) || { echo "build failed" >> $LOG; exit 1; }
echo "$(date) rerun with preload" >> $LOG
for pair in medical:olifant-pubmed general_text:olifant-mistral; do
  t=${pair%%:*}; m=${pair##*:}
  echo "--- $t, preload" >> $LOG
  venv/bin/python benchmarks/run_llamaserver_igtree.py --server llama.cpp-igtree/build/bin/llama-server --model "$GGUF" \
    --igtree models/gguf/$m.gguf --tasks $t --n-prompts 100 --gpu-layers 0 --threads 16 \
    --configs plain igtree:n5:p0.8:c3 igtree:n5:p0.8:c2 plain:again \
    --output results/results_llamaserver_igtree_x86_${t}_preload.csv >> $LOG 2>&1
done
echo "$(date) rerun done" >> $LOG
