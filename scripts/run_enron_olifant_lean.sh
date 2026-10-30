#!/bin/bash
# Paper C with Olifant as the only memory: socio20/socio10 Olifant memories (CPU),
# the colleague's Olifant memory under the plain model (GPU), per-author
# keystrokes. Waits for the edge energy run so it does not disturb its power log.
cd "$(dirname "$0")/.."
PY=/Users/antalb/opt/miniconda3/envs/ml3.12/bin/python
while pgrep -f "run_edge_energy.sh" >/dev/null; do sleep 30; done
for f in summary combined; do
    test -f logs/enron_olifant_$f.v1.txt || cp logs/enron_olifant_$f.txt logs/enron_olifant_$f.v1.txt
done
$PY scripts/enron_olifant.py narrow > logs/enron_olifant_narrow.txt 2>&1 || { echo "narrow failed"; exit 1; }
$PY scripts/enron_olifant.py summary > logs/enron_olifant_summary.txt 2>&1 || { echo "summary failed"; exit 1; }
echo "summary done"
$PY scripts/enron_olifant.py score_extra > logs/enron_olifant_score_extra.txt 2>&1 || { echo "score_extra failed"; exit 1; }
$PY scripts/enron_olifant.py combined > logs/enron_olifant_combined.txt 2>&1 || { echo "combined failed"; exit 1; }
$PY scripts/enron_olifant.py keystrokes > logs/enron_olifant_keystrokes.txt 2>&1 || { echo "keystrokes failed"; exit 1; }
echo "all done"
