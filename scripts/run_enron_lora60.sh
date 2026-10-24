#!/bin/bash
# Adapters trained only on history emails of 60+ words (the test selection),
# a clean length match for the lora targets; then rescoring and the checks.
#   scripts/run_enron_lora60.sh
set -e
cd "$(dirname "$0")/.."
PY=/Users/antalb/opt/miniconda3/envs/ml3.12/bin/python
caffeinate -is -w $$ &
$PY scripts/enron_personal_followup.py lora --min-words 60 >> logs/enron_lora60.log 2>&1
$PY scripts/enron_personal_pilot.py score >> logs/enron_score.log 2>&1
$PY scripts/enron_personal_pilot.py summary > logs/enron_summary.txt 2>&1
$PY scripts/enron_signatures.py > logs/enron_signatures_summary.txt 2>&1
$PY scripts/enron_leakage.py >> logs/enron_leakage.log 2>&1
$PY scripts/enron_leakage.py --summary > logs/enron_leakage_summary.txt 2>&1
echo done
