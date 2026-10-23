#!/bin/bash
# Lenient-acceptance follow-up (2026-10-22): guarded rules (live decoding), the
# verifier's own sampled outputs as reference, then the per-token audit of all
# outputs. Waits for a running edge_drafter_client to finish and stops the edge
# verifier server first (two fp16 Qwen copies do not fit in 32 GB).
#   scripts/run_lenient_followup.sh
set -e
cd "$(dirname "$0")/.."
PY=/Users/antalb/opt/miniconda3/envs/ml3.12/bin/python
while pgrep -f edge_drafter_client >/dev/null; do sleep 30; done
pkill -f edge_verifier_server || true
sleep 10
caffeinate -is -w $$ &
# Cheap GPU steps first so a bug shows within minutes (all resumable): 5 sampled
# outputs, then the audit of the existing 900 lenient outputs.
$PY scripts/lenient_sampling_ref.py --n 1 --temps 0.7 --seeds 0 > logs/lenient_sampling_ref.log 2>&1
$PY scripts/lenient_audit.py > logs/lenient_audit.log 2>&1
$PY scripts/lenient_live.py --rules "ratio>=0.5" "ratio>=0.5+norep" "rank<=10+norep" > logs/lenient_guarded.log 2>&1
$PY scripts/lenient_sampling_ref.py >> logs/lenient_sampling_ref.log 2>&1
$PY scripts/lenient_audit.py >> logs/lenient_audit.log 2>&1
$PY scripts/lenient_audit.py --summary > logs/lenient_audit_summary.txt 2>&1
$PY scripts/lenient_live.py --summary > logs/lenient_live_summary.txt 2>&1
echo done
