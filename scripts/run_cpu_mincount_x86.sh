#!/bin/bash
# Strato: probability gate plus a minimum number of training examples behind
# the predicted token, on general and then medical text.
cd /root/olifant-cpu || exit 1
export PATH=/root/olifant-cpu/local/bin:$PATH
export LD_LIBRARY_PATH=/root/olifant-cpu/local/lib
LOG=logs/mincount.log
echo "$(date) start" >> $LOG
V="lazy:5:p0.8 lazy:5:p0.8:c2 lazy:5:p0.8:c5 lazy:5:p0.8:c20 merged:5:p0.8:c5 merged:5:p0.8:c20"
venv/bin/python benchmarks/run_benchmark_cpu.py variants --threads 16 --tasks general_text --n-prompts 100 \
  --model models/olifant-mistral --dist-model models/olifant-mistral --variants $V \
  --output results/results_cpu_mincount_x86_general.csv >> $LOG 2>&1
echo "$(date) general done" >> $LOG
venv/bin/python benchmarks/run_benchmark_cpu.py variants --threads 16 --tasks medical --n-prompts 100 \
  --dist-model models/olifant-pubmed --variants $V \
  --output results/results_cpu_mincount_x86_medical.csv >> $LOG 2>&1
echo "$(date) all done" >> $LOG
