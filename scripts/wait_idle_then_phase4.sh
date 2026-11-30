#!/bin/bash
# start the timing only after the 1-minute load has stayed under 0.5 for ten minutes
n=0
while [ $n -lt 10 ]; do
  if awk "{exit !(\$1 < 0.5)}" /proc/loadavg; then n=$((n+1)); else n=0; fi
  sleep 60
done
exec bash /root/olifant-cpu/scripts/run_igtree_phase4_x86.sh
