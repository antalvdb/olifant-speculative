#!/bin/bash
# Enron personalisation pilot: Qwen targets on the GPU, then the drafter replay.
#   scripts/run_enron_pilot.sh
set -e
cd "$(dirname "$0")/.."
PY=/Users/antalb/opt/miniconda3/envs/ml3.12/bin/python
caffeinate -is -w $$ &
$PY scripts/enron_personal_pilot.py prepare > logs/enron_prepare.log 2>&1
$PY scripts/enron_personal_pilot.py score > logs/enron_score.log 2>&1
$PY scripts/enron_personal_pilot.py summary > logs/enron_summary.txt 2>&1
echo done
