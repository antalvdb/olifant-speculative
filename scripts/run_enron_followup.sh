#!/bin/bash
# Enron follow-ups (2026-10-23): lenient personal drafting, the Claude judge on
# it, then per-author LoRA adapters (targets of kind "lora" + style meter) and
# the pilot replay of the new targets. Waits for the ratio sweep runner.
#   scripts/run_enron_followup.sh
set -e
cd "$(dirname "$0")/.."
PY=/Users/antalb/opt/miniconda3/envs/ml3.12/bin/python
F=scripts/enron_personal_followup.py
while pgrep -f run_ratio_sweep.sh >/dev/null; do sleep 60; done
caffeinate -is -w $$ &
$PY $F lenient > logs/enron_lenient.log 2>&1
$PY $F judge-submit > logs/enron_judge.log 2>&1
# LoRA is the untested part: a failure must not stop the rest.
if $PY $F lora > logs/enron_lora.log 2>&1; then
    $PY scripts/enron_personal_pilot.py score >> logs/enron_score.log 2>&1
    $PY scripts/enron_personal_pilot.py summary > logs/enron_summary.txt 2>&1
else
    echo "lora failed, see logs/enron_lora.log"
fi
$PY $F judge-collect >> logs/enron_judge.log 2>&1
$PY $F judge-summary > logs/enron_judge_summary.txt 2>&1
$PY $F summary > logs/enron_followup_summary.txt 2>&1
echo done
