#!/bin/bash
# Three checks on the Enron results: length-matched lora targets (GPU, started
# separately as pid 32597), signature stripping, named-entity leakage.
#   scripts/run_enron_checks.sh
set -e
cd "$(dirname "$0")/.."
PY=/Users/antalb/opt/miniconda3/envs/ml3.12/bin/python
caffeinate -is -w $$ &
while pgrep -f "enron_personal_followup.py lora-long" > /dev/null; do sleep 60; done
$PY scripts/enron_personal_pilot.py score >> logs/enron_score.log 2>&1
$PY scripts/enron_personal_pilot.py summary > logs/enron_summary.txt 2>&1
$PY scripts/enron_signatures.py > logs/enron_signatures_summary.txt 2>&1
mv results/edge_study/enron_leakage.jsonl results/edge_study/enron_leakage_v1.jsonl
$PY scripts/enron_leakage.py > logs/enron_leakage.log 2>&1
$PY scripts/enron_leakage.py --summary > logs/enron_leakage_summary.txt 2>&1
echo done
