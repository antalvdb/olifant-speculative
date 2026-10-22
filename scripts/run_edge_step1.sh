#!/bin/bash
# Step 1 of the edge-drafter study: local latency sweep against one backend.
#   scripts/run_edge_step1.sh mlx|hf LABEL [MODEL]
set -e
cd "$(dirname "$0")/.."
BACKEND=$1
# mlx_lm lives in py311; the hf backend needs accelerate, which is in ml3.12.
P=/Users/antalb/opt/miniconda3/envs/py311/bin/python
PS=$P
if [ "$BACKEND" = hf ]; then PS=/Users/antalb/opt/miniconda3/envs/ml3.12/bin/python; fi
LABEL=${2:-$1}
MODEL=${3:+--model $3}
$PS scripts/edge_verifier_server.py --backend "$BACKEND" $MODEL > "logs/edge_server_$LABEL.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER' EXIT
until grep -q serving "logs/edge_server_$LABEL.log"; do sleep 2; done
$P scripts/edge_drafter_client.py --label "$LABEL" --n 10 --max-tokens 300 --conditions \
    server-greedy server-pld-k8 server-pld-k32 \
    edge-pld-k8-rtt0 edge-pld-k32-rtt0 \
    edge-pld-k8-rtt30 edge-pld-k32-rtt30 \
    edge-pld-k8-rtt100 edge-pld-k32-rtt100
