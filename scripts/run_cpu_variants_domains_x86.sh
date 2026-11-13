#!/bin/bash
# Strato: the best decoder variants on medical and general text, after phase 0.
cd /root/olifant-cpu || exit 1
export PATH=/root/olifant-cpu/local/bin:$PATH
export LD_LIBRARY_PATH=/root/olifant-cpu/local/lib
LOG=logs/variants_domains.log
while pgrep -f "[r]un_cpu_followups_x86.sh|[r]un_general_after_followups.sh|[r]un_phase0_ngram_cache_x86.sh" > /dev/null; do sleep 60; done
echo "$(date) start" >> $LOG
V="lazy:3 lazy:5 lazy:5:p0.8 merged:5:p0.8 merged:8:p0.8 merged:5:p0.5"
venv/bin/python benchmarks/run_benchmark_cpu.py variants --threads 16 --tasks medical --n-prompts 100 \
  --dist-model models/olifant-pubmed --variants $V \
  --output results/results_cpu_variants_x86_medical.csv >> $LOG 2>&1
echo "$(date) medical variants done" >> $LOG
venv/bin/python benchmarks/run_benchmark_cpu.py variants --threads 16 --tasks general_text --n-prompts 100 \
  --model models/olifant-mistral --dist-model models/olifant-mistral --variants $V \
  --output results/results_cpu_variants_x86_general.csv >> $LOG 2>&1
echo "$(date) all done" >> $LOG
