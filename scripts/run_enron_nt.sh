#!/bin/bash
# Next-token accuracy with top-N sociolects, then the bootstrap test.
set -e
cd "$(dirname "$0")/.."
PY=/Users/antalb/opt/miniconda3/envs/ml3.12/bin/python
caffeinate -is -w $$ &
$PY scripts/enron_nexttoken.py prepare > logs/enron_nt_prepare.log 2>&1
$PY scripts/enron_nexttoken.py score > logs/enron_nt_score.log 2>&1
$PY scripts/enron_nexttoken.py summary > logs/enron_nt_summary.txt 2>&1
$PY scripts/enron_nexttoken.py significance > logs/enron_nt_significance.txt 2>&1
echo done
