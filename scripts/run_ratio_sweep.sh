#!/bin/bash
# Ratio threshold sweep for lenient acceptance (2026-10-23): ratio>=0.3/0.2/0.1
# live (drafter pld+olifant), low-temperature samples (T=0.3/0.5, seed 0) as the
# matched-deviation baseline, audit, then the Claude judge on that set.
# Waits for the Enron pilot runner to finish (one Qwen copy at a time).
#   scripts/run_ratio_sweep.sh
set -e
cd "$(dirname "$0")/.."
PY=/Users/antalb/opt/miniconda3/envs/ml3.12/bin/python
while pgrep -f run_enron_pilot.sh >/dev/null; do sleep 60; done
caffeinate -is -w $$ &
$PY scripts/lenient_live.py --drafters pld+olifant --rules "ratio>=0.3" "ratio>=0.2" "ratio>=0.1" > logs/lenient_sweep.log 2>&1
$PY scripts/lenient_sampling_ref.py --temps 0.3 0.5 --seeds 0 >> logs/lenient_sampling_ref.log 2>&1
$PY scripts/lenient_audit.py >> logs/lenient_audit.log 2>&1
$PY scripts/lenient_audit.py --summary > logs/lenient_audit_summary.txt 2>&1
$PY scripts/lenient_live.py --summary > logs/lenient_live_summary.txt 2>&1
$PY scripts/lenient_judge.py submit sweep > logs/lenient_judge_sweep.log 2>&1
$PY scripts/lenient_judge.py collect sweep >> logs/lenient_judge_sweep.log 2>&1
$PY scripts/lenient_judge.py summary sweep > logs/lenient_judge_sweep_summary.txt 2>&1
echo done
