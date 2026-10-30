#!/bin/bash
# Energy of edge drafting against server-side decoding, measured on the verifier
# server (Mac Studio, CPU+GPU+ANE power from powermetrics).
#
# Start powermetrics first, in a separate terminal (sudo):
#   sudo powermetrics --samplers cpu_power,gpu_power,ane_power -i 1000 -f text > /tmp/edge_power.txt
# then:
#   scripts/run_edge_energy.sh /tmp/edge_power.txt [LABEL]
# and afterwards:
#   python scripts/analyze_edge_energy.py --label LABEL --power-log /tmp/edge_power.txt
#
# Client and server run on the Mac with injected RTT, as in the step 1 sweep, so
# the RTT gaps are server idle time. Idle power with the model loaded is recorded
# for 90 s before and after the run, to separate dynamic energy from idle draw.
set -e
cd "$(dirname "$0")/.."
POWERLOG=${1:?usage: run_edge_energy.sh POWERLOG [LABEL]}
LABEL=${2:-energy-$(date +%Y%m%d)}
PS=/Users/antalb/opt/miniconda3/envs/ml3.12/bin/python
P=/Users/antalb/opt/miniconda3/envs/py311/bin/python

# Preflight: powermetrics must be writing, and no backup or indexing running.
n0=$(grep -c 'Combined Power' "$POWERLOG" || true)
sleep 3
n1=$(grep -c 'Combined Power' "$POWERLOG" || true)
if [ "$n1" -le "$n0" ]; then echo "powermetrics is not writing to $POWERLOG"; exit 1; fi
if tmutil status | grep -q 'Running = 1'; then echo "Time Machine backup running; wait for it"; exit 1; fi
mdutil -s / | grep -q 'disabled' || echo "WARNING: Spotlight indexing is on (sudo mdutil -a -i off)"

( while true; do echo "$(date +%s) $(ps -axo %cpu,comm | awk '/mediaanalysisd|photoanalysisd|mds_stores|mdworker|knowledgeconstructiond|spotlightknowledged|backupd/ {s+=$1} END {print s+0}')"; sleep 10; done ) >> "logs/edge_interference_$LABEL.log" &
MON=$!
$PS scripts/edge_verifier_server.py --backend hf --model Qwen/Qwen2.5-7B-Instruct > "logs/edge_server_$LABEL.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER $MON' EXIT
# The Mac idle-sleeps under a waiting server (2026-10-22).
caffeinate -is -w $SERVER &
until grep -q serving "logs/edge_server_$LABEL.log"; do sleep 2; done

IDLE="logs/edge_energy_$LABEL.idle"
t=$(date +%s); sleep 90; echo "$t $(date +%s)" >> "$IDLE"
$P scripts/edge_drafter_client.py --label "$LABEL" --n 10 --max-tokens 300 --conditions \
    server-greedy server-pld-k32 \
    edge-pld-k8-rtt0 edge-pld-k32-rtt0 \
    edge-pld-k32-rtt30 edge-pld-k32-rtt100
t=$(date +%s); sleep 90; echo "$t $(date +%s)" >> "$IDLE"
echo "done; now: python scripts/analyze_edge_energy.py --label $LABEL --power-log $POWERLOG"
