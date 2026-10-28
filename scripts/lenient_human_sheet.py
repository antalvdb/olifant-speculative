"""Blind human check of the lenient judge: a sample of the judged pairs as a
self-contained HTML rating page, plus the key that unblinds it.

Sample: per task, 3 prompts for each of ratio>=0.2, typical, rank<=10 and
sample-T0.7 (60 pairs), skipping pairs whose two texts are identical. Each pair
is shown once, in a random order (seeded); the rater picks A, B or tie. The page
keeps the answers in the browser and exports them as a CSV file.

    python scripts/lenient_human_sheet.py make      # write page and key
    python scripts/lenient_human_sheet.py score lenient_human_verdicts.csv

Output: docs/human_check/lenient_human_check.html, lenient_human_key.json.
"""
from __future__ import annotations

import csv
import html
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lenient_judge as J  # noqa: E402

DIR = J.L.ROOT / "docs" / "human_check"
PAGE = DIR / "lenient_human_check.html"
KEY = DIR / "lenient_human_key.json"
CONDS = ["ratio>=0.2", "typical", "rank<=10", "sample-T0.7-s0"]
PER_TASK = 3
SEED = 7

STYLE = """
:root { --bg:#fbfaf7; --fg:#1f1f1f; --muted:#666; --card:#fff; --line:#ddd; --acc:#2a5db0; }
@media (prefers-color-scheme: dark) { :root { --bg:#161616; --fg:#e8e8e8; --muted:#aaa;
  --card:#202020; --line:#3a3a3a; --acc:#7aa7f0; } }
body { background:var(--bg); color:var(--fg); font:16px/1.5 Georgia, serif; margin:0 auto;
  max-width:1100px; padding:16px; }
h1 { font-size:1.4em; } .muted { color:var(--muted); font-size:.9em; }
.item { background:var(--card); border:1px solid var(--line); border-radius:8px;
  padding:16px; margin:24px 0; }
.instr { white-space:pre-wrap; font-size:.9em; border-left:3px solid var(--line);
  padding-left:10px; margin:8px 0 12px; }
.pair { display:grid; grid-template-columns:1fr 1fr; gap:12px; }
@media (max-width:700px) { .pair { grid-template-columns:1fr; } }
.resp { white-space:pre-wrap; border:1px solid var(--line); border-radius:6px; padding:10px;
  font-size:.92em; }
.resp h3 { margin:0 0 6px; font-size:1em; }
.choice { margin-top:10px; display:flex; gap:18px; flex-wrap:wrap; }
.bar { position:sticky; top:0; background:var(--bg); padding:8px 0; border-bottom:1px solid var(--line);
  display:flex; gap:16px; align-items:center; z-index:1; }
button { font:inherit; padding:6px 14px; border-radius:6px; border:1px solid var(--acc);
  background:var(--acc); color:#fff; cursor:pointer; }
"""

SCRIPT = """
const KEY = 'lenient-human-check-v1';
function load() { try { return JSON.parse(localStorage.getItem(KEY) || '{}'); } catch (e) { return {}; } }
function save(v) { try { localStorage.setItem(KEY, JSON.stringify(v)); } catch (e) {} }
const state = load();
function count() {
  const n = document.querySelectorAll('.item').length;
  document.getElementById('done').textContent = Object.keys(state).length + ' / ' + n + ' rated';
}
document.querySelectorAll('input[type=radio]').forEach(r => {
  if (state[r.name] === r.value) r.checked = true;
  r.addEventListener('change', () => { state[r.name] = r.value; save(state); count(); });
});
count();
document.getElementById('export').addEventListener('click', () => {
  const rows = ['item,verdict'].concat(Object.entries(state).map(([k, v]) => k + ',' + v));
  const a = document.createElement('a');
  a.href = URL.createObjectURL(new Blob([rows.join('\\n') + '\\n'], {type: 'text/csv'}));
  a.download = 'lenient_human_verdicts.csv';
  a.click();
});
"""


def make():
    rnd = random.Random(SEED)
    J.LENIENT, J.SAMPLES = CONDS[:3], CONDS[3:]
    by = {}
    for cid, task, pid, cond, order, user, a, b in J.pairs():
        if order == "greedy-first" and a.strip() != b.strip():
            by.setdefault((task, cond), []).append((pid, user, a, b))
    items = []
    for (task, cond), ps in sorted(by.items()):
        for pid, user, greedy, other in rnd.sample(ps, min(PER_TASK, len(ps))):
            items.append({"task": task, "prompt_id": pid, "condition": cond,
                          "user": user, "greedy": greedy, "other": other})
    rnd.shuffle(items)
    key = {}
    parts = []
    for i, it in enumerate(items, 1):
        name = f"item{i:02d}"
        greedy_first = rnd.random() < 0.5
        a, b = (it["greedy"], it["other"]) if greedy_first else (it["other"], it["greedy"])
        key[name] = {k: it[k] for k in ("task", "prompt_id", "condition")} | {
            "greedy_slot": "A" if greedy_first else "B"}
        radios = "".join(f'<label><input type="radio" name="{name}" value="{v}"> {lab}</label>'
                         for v, lab in (("A", "A is better"), ("tie", "Tie"), ("B", "B is better")))
        parts.append(f"""<div class="item" id="{name}"><b>{i}.</b>
<div class="instr">{html.escape(it['user'])}</div>
<div class="pair"><div class="resp"><h3>A</h3>{html.escape(a)}</div>
<div class="resp"><h3>B</h3>{html.escape(b)}</div></div>
<div class="choice">{radios}</div></div>""")
    head = J.INSTRUCTIONS.split("<instruction>")[0].strip()
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Lenient Human Check</title><style>{STYLE}</style></head><body>
<h1>Pairwise check: which response is better?</h1>
<p class="muted">{html.escape(head)}</p>
<p class="muted">Your choices are kept in this browser. When done, press "Export CSV" and send the file.</p>
<div class="bar"><span id="done"></span><button id="export">Export CSV</button></div>
{''.join(parts)}
<script>{SCRIPT}</script></body></html>"""
    DIR.mkdir(parents=True, exist_ok=True)
    PAGE.write_text(page, encoding="utf-8")
    KEY.write_text(json.dumps(key, indent=1))
    print(f"{len(items)} items -> {PAGE}\nkey -> {KEY}")
    print(Counter((it["task"], it["condition"]) for it in items))


def score(path):
    key = json.loads(KEY.read_text())
    human = {r["item"]: r["verdict"] for r in csv.DictReader(open(path))}
    claude = {}
    for f in ("lenient_judge.jsonl", "lenient_judge_sweep.jsonl"):
        by = {}
        for r in map(json.loads, (J.L.STUDY / f).open()):
            by.setdefault((r["task"], r["condition"], r["prompt_id"]), {})[r["order"]] = r.get("verdict")
        for k, v in by.items():
            a, b = v.get("greedy-first"), v.get("greedy-second")
            if a and b:
                claude[k] = a if a == b else "tie"
    rows = []
    for name, k in key.items():
        if name not in human:
            continue
        h = human[name]
        hv = "tie" if h == "tie" else "greedy" if h == k["greedy_slot"] else "other"
        rows.append((k["condition"], hv, claude.get((k["task"], k["condition"], k["prompt_id"]))))
    from lenient_judge_mistral import kappa

    print(f"{len(rows)} items rated; agreement with Claude "
          f"{sum(h == c for _, h, c in rows) / len(rows):.3f}, "
          f"Cohen's kappa {kappa([h for _, h, _ in rows], [c for _, _, c in rows]):.3f}")
    for cond in CONDS:
        hs = Counter(h for c, h, _ in rows if c == cond)
        cs = Counter(x for c, _, x in rows if c == cond)
        print(f"{cond:16s} human o/t/g {hs['other']}/{hs['tie']}/{hs['greedy']}   "
              f"Claude {cs['other']}/{cs['tie']}/{cs['greedy']}")


if __name__ == "__main__":
    {"make": make, "score": lambda: score(sys.argv[2])}[sys.argv[1]]()
