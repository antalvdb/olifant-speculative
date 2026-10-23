#!/bin/bash
# Rerun of the LoRA part of run_enron_followup.sh after the out-of-memory fix.
#   scripts/run_enron_lora.sh
set -e
cd "$(dirname "$0")/.."
PY=/Users/antalb/opt/miniconda3/envs/ml3.12/bin/python
F=scripts/enron_personal_followup.py
caffeinate -is -w $$ &
$PY $F lora >> logs/enron_lora.log 2>&1
$PY scripts/enron_personal_pilot.py score >> logs/enron_score.log 2>&1
$PY scripts/enron_personal_pilot.py summary > logs/enron_summary.txt 2>&1
$PY $F summary > logs/enron_followup_summary.txt 2>&1
echo done
