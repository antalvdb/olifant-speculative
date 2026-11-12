#!/bin/bash
# Wait until the machine is free (no GPU experiment holding memory), then run
# the CPU-only pass-width test and benchmark. Usage: run_cpu_bench_when_idle.sh [pid-to-wait-for]
cd "$(dirname "$0")/.." || exit 1
LOG=logs/cpu_bench-$(date +%Y%m%d).log
[ -n "$1" ] && while kill -0 "$1" 2>/dev/null; do sleep 60; done
while :; do
  free=$(memory_pressure | awk '/free percentage/ {gsub("%","",$NF); print $NF}')
  [ "${free:-0}" -ge 60 ] && break
  echo "$(date) waiting: memory free ${free}%" >> "$LOG"; sleep 300
done
echo "$(date) start; memory free ${free}%; $(tmutil status | grep Running)" >> "$LOG"
for t in 4 6 8; do
  .venv-cpu/bin/python benchmarks/run_benchmark_cpu.py width --threads $t --reps 20 2>/dev/null >> logs/cpu_width-$(date +%Y%m%d).txt
done
.venv-cpu/bin/python benchmarks/run_benchmark_cpu.py bench --threads 8 \
  --tasks legal medical general_text --n-prompts 100 \
  --output results/results_cpu_llamacpp.csv >> "$LOG" 2>&1
echo "$(date) done" >> "$LOG"
