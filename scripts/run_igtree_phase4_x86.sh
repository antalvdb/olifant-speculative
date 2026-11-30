#!/bin/bash
# Phase 4 of the llama.cpp integration on the x86 server: convert, check the
# reader against TiMBL, time the native igtree drafter on CPU (16 threads).
set -u
cd /root/olifant-cpu
PY=venv/bin/python
LOG=logs/igtree_phase4_x86.log
GGUF=$(ls ~/.cache/huggingface/hub/models--TheBloke--Mistral-7B-v0.1-GGUF/snapshots/*/mistral-7b-v0.1.Q4_K_M.gguf | head -1)
SERVER=llama.cpp-igtree/build/bin/llama-server
G=models/gguf
echo "$(date) start" >> $LOG
for m in olifant-eurlex olifant-pubmed olifant-mistral; do
  [ -s $G/$m.gguf ] || $PY scripts/ibase_to_gguf.py models/$m --output $G/$m.gguf 2>&1 | grep -E "ibase:|\{|rror" >> $LOG
done
echo "$(date) conversions done" >> $LOG
bench() {
  echo "--- $1" >> $LOG
  $PY benchmarks/run_llamaserver_igtree.py --server $SERVER --model "$GGUF" --igtree $G/$2.gguf \
    --tasks $1 --n-prompts 100 --gpu-layers 0 --threads 16 \
    --configs plain igtree:n5:p0.8:c3 igtree:n5:p0.8:c2 igtree:n5:p0:c0 plain:again \
    --output results/results_llamaserver_igtree_x86_$1.csv >> $LOG 2>&1
  echo "$(date) $1 done; load $(cut -d" " -f1-3 /proc/loadavg)" >> $LOG
}
bench legal olifant-eurlex
bench medical olifant-pubmed
bench general_text olifant-mistral
# the large general model has no counts, so no gate: ungated only
echo "--- general_text, large model without counts" >> $LOG
$PY benchmarks/run_llamaserver_igtree.py --server $SERVER --model "$GGUF" --igtree $G/olifant-fineweb-nodist.gguf \
  --tasks general_text --n-prompts 100 --gpu-layers 0 --threads 16 \
  --configs plain igtree:n5:p0:c0 igtree:n3:p0:c0 \
  --output results/results_llamaserver_igtree_x86_general_large.csv >> $LOG 2>&1
echo "$(date) timing done" >> $LOG
echo "$(date) all done" >> $LOG
