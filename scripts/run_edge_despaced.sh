#!/bin/bash
# English correction with and without WikiText spacing, same day, same server.
#   scripts/run_edge_despaced.sh [LABEL]
set -e
cd "$(dirname "$0")/.."
PS=/Users/antalb/opt/miniconda3/envs/ml3.12/bin/python
LABEL=${1:-despaced-$(date +%Y%m%d)}
$PS scripts/edge_verifier_server.py --backend hf --model Qwen/Qwen2.5-7B-Instruct > "logs/edge_server_$LABEL.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER' EXIT
caffeinate -is -w $SERVER &
until grep -q serving "logs/edge_server_$LABEL.log"; do sleep 2; done
for COND in server-greedy server-pld-k8 server-pld-k32 edge-pld-k8-rtt30 edge-pld-k32-rtt30 edge-pld-k32-rtt100; do
    $PS scripts/edge_drafter_client.py --label "$LABEL" --n 10 --max-tokens 300 \
        --tasks correct_en --conditions $COND
    $PS scripts/edge_drafter_client.py --label "$LABEL" --n 10 --max-tokens 300 \
        --refs results/api_probe/stage2_refs_correct_en_plain.jsonl \
        --tasks correct_en_plain --conditions $COND
done
