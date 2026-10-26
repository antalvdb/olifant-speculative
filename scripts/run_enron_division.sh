#!/bin/bash
# Division sociolects: co-recipient random controls (CPU), then verifier
# passes over all memories' proposals (GPU), then the summaries.
set -e
cd "$(dirname "$0")/.."
PY=/Users/antalb/opt/miniconda3/envs/ml3.12/bin/python
caffeinate -is -w $$ &
$PY scripts/enron_division.py controls corec > logs/enron_division_controls_corec.log 2>&1
$PY scripts/enron_division.py controls-summary > logs/enron_division_controls_summary.txt 2>&1
$PY scripts/enron_division.py score > logs/enron_division_score.log 2>&1
$PY scripts/enron_division.py combined > logs/enron_division_combined.txt 2>&1
echo done
