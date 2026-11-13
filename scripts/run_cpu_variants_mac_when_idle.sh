#!/bin/bash
# Mac Studio follow-ups, CPU only: rerun the legal prompts disturbed by a GPU
# test, then run the decoder variants on legal, medical and general text.
# Waits until no other experiment holds the machine.
cd "$(dirname "$0")/.." || exit 1
LOG=logs/cpu_variants_mac-$(date +%Y%m%d).log
PY=.venv-cpu/bin/python
while :; do
  free=$(memory_pressure | awk '/free percentage/ {gsub("%","",$NF); print $NF}')
  if ! pgrep -f "experiments/joint_multilingual.py" > /dev/null && [ "${free:-0}" -ge 60 ]; then break; fi
  echo "$(date) waiting: memory free ${free}%" >> "$LOG"; sleep 300
done
echo "$(date) start; memory free ${free}%" >> "$LOG"

# 1. drop and rerun the 11 disturbed legal prompts (eurlex-55 .. eurlex-65)
$PY - >> "$LOG" 2>&1 <<'PY'
import csv, shutil
p = "results/results_cpu_llamacpp.csv"
shutil.copy(p, p + ".before_rerun")
bad = {f"eurlex-{i}" for i in range(55, 66)}
rows = list(csv.DictReader(open(p)))
keep = [r for r in rows if not (r["task"] == "legal" and r["prompt_id"] in bad)]
with open(p, "w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(keep)
print("dropped", len(rows) - len(keep), "rows")
PY
$PY benchmarks/run_benchmark_cpu.py bench --threads 8 --tasks legal --n-prompts 100 \
  --output results/results_cpu_llamacpp.csv >> "$LOG" 2>&1
echo "$(date) rerun done" >> "$LOG"

# 2. decoder variants per domain
V="lazy:3 lazy:5 lazy:5:p0.8 merged:5:p0.8 merged:8:p0.8 merged:5:p0.5"
$PY benchmarks/run_benchmark_cpu.py variants --threads 8 --tasks legal --n-prompts 100 \
  --dist-model models/olifant-eurlex --variants $V \
  --output results/results_cpu_variants_mac_legal.csv >> "$LOG" 2>&1
echo "$(date) legal variants done" >> "$LOG"
$PY benchmarks/run_benchmark_cpu.py variants --threads 8 --tasks medical --n-prompts 100 \
  --dist-model models/olifant-pubmed --variants $V \
  --output results/results_cpu_variants_mac_medical.csv >> "$LOG" 2>&1
echo "$(date) medical variants done" >> "$LOG"
# general text: a smaller general model that stores distributions, used for all variants
$PY benchmarks/run_benchmark_cpu.py variants --threads 8 --tasks general_text --n-prompts 100 \
  --model models/olifant-mistral --dist-model models/olifant-mistral --variants $V \
  --output results/results_cpu_variants_mac_general.csv >> "$LOG" 2>&1
echo "$(date) all done" >> "$LOG"
