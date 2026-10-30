"""Remove the rows of an edge energy run that overlapped background load, so
that run_edge_energy.sh (resumable) measures them again. Keeps a backup."""
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
label, limit = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 50
out = ROOT / "results" / "edge_study" / f"step1_{label}.jsonl"
busy = [int(t) for t, c in (l.split() for l in (ROOT / "logs" / f"edge_interference_{label}.log").open())
        if float(c) > limit]
rows = [json.loads(l) for l in out.open()]
keep = [r for r in rows if not any(r["t_start"] - 10 <= t <= r["t_end"] for t in busy)]
shutil.copy(out, out.with_suffix(".jsonl.bak-busy"))
with out.open("w") as f:
    for r in keep:
        f.write(json.dumps(r) + "\n")
print(f"{len(rows) - len(keep)} rows dropped, {len(keep)} kept")
