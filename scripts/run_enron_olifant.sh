#!/bin/bash
# Olifant memories for paper C: wait for the general model, then train and test
# all memories (CPU), summarise, score with the verifiers (GPU), combine.
cd "$(dirname "$0")/.."
PY=/Users/antalb/opt/miniconda3/envs/ml3.12/bin/python
while pgrep -f "enron_olifant.py general" >/dev/null; do sleep 30; done
test -f results/edge_study/enron_olifant/general.l4r0.igtree.ibase || { echo "general model missing"; exit 1; }
$PY scripts/enron_olifant.py prepare > logs/enron_olifant_prepare.txt 2>&1 || { echo "prepare failed"; exit 1; }
$PY scripts/enron_olifant.py summary > logs/enron_olifant_summary.txt 2>&1 || { echo "summary failed"; exit 1; }
echo "summary done"
$PY scripts/enron_olifant.py score > logs/enron_olifant_score.txt 2>&1 || { echo "score failed"; exit 1; }
$PY scripts/enron_olifant.py combined > logs/enron_olifant_combined.txt 2>&1 || { echo "combined failed"; exit 1; }
echo "all done"
