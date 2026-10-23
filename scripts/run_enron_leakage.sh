#!/bin/bash
# Privacy leakage replay (CPU) after the LoRA run, so the "lora" targets exist.
#   scripts/run_enron_leakage.sh
set -e
cd "$(dirname "$0")/.."
PY=/Users/antalb/opt/miniconda3/envs/ml3.12/bin/python
while pgrep -f run_enron_lora.sh >/dev/null; do sleep 60; done
$PY scripts/enron_leakage.py > logs/enron_leakage.log 2>&1
$PY scripts/enron_leakage.py --summary > logs/enron_leakage_summary.txt 2>&1
echo done
