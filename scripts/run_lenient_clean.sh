#!/bin/bash
# Clean wall-clock run for the lenient paper: plain greedy (drafter none) and
# pld+olifant under the main rules, all 50 prompts, prompt-major so conditions
# interleave. Run with Spotlight off and no Time Machine backup.
set -e
cd "$(dirname "$0")/.."
PY=/Users/antalb/opt/miniconda3/envs/ml3.12/bin/python
caffeinate -is -w $$ &
tmutil status | grep -q "Running = 0" || { echo "Time Machine running"; exit 1; }
$PY scripts/lenient_live.py --out lenient_live_clean.jsonl --drafters none --rules exact
$PY scripts/lenient_live.py --out lenient_live_clean.jsonl --drafters pld+olifant \
    --rules exact "ratio>=0.5" "ratio>=0.3" "ratio>=0.2" "ratio>=0.1" typical "rank<=3"
$PY scripts/lenient_live.py --out lenient_live_clean.jsonl --summary > logs/lenient_clean_summary.txt
echo done
