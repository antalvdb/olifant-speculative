#!/bin/bash
# Rerun the step 1 conditions that background GPU load (mediaanalysisd,
# 2026-10-20 21:57 to 04:20) contaminated, logging competing CPU every 10 s.
#   scripts/run_edge_step1_rerun.sh LABEL MODEL CONDITION...
set -e
cd "$(dirname "$0")/.."
LABEL=$1; MODEL=$2; shift 2
PS=/Users/antalb/opt/miniconda3/envs/ml3.12/bin/python
P=/Users/antalb/opt/miniconda3/envs/py311/bin/python
( while true; do echo "$(date +%s) $(ps -axo %cpu,comm | awk '/mediaanalysisd|photoanalysisd|mds_stores|mdworker/ {s+=$1} END {print s+0}')"; sleep 10; done ) > "logs/edge_interference_$LABEL.log" &
MON=$!
$PS scripts/edge_verifier_server.py --backend hf --model "$MODEL" > "logs/edge_server_$LABEL.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER $MON' EXIT
until grep -q serving "logs/edge_server_$LABEL.log"; do sleep 2; done
$P scripts/edge_drafter_client.py --label "$LABEL" --n 10 --max-tokens 300 --conditions "$@"
