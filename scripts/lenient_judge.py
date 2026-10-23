"""Blind pairwise judgement of lenient and sampled outputs against plain greedy.

Claude Opus 5.5 (Message Batches API, half price) sees the instruction and two
responses (A and B) and picks the better one or a tie.
Every pair is judged in both orders, so position bias cancels and the share of
order-consistent verdicts is reported. Compared with greedy decoding (the
lossless output): lenient rules with the pld+olifant drafter (the original
typical / rank<=3 / rank<=10 and the guarded ratio>=0.5 / +norep rules) and the
verifier's own samples (T=0.7 and T=1.0, seed 0).

    python scripts/lenient_judge.py submit     # build and submit the batch
    python scripts/lenient_judge.py collect    # wait for it, write results
    python scripts/lenient_judge.py summary
    python scripts/lenient_judge.py submit sweep   # second set: ratio sweep vs low-T samples

Key: ANTHROPIC_API_KEY from ~/.config/olifant/api-keys.env (read, not sourced).
Output: results/edge_study/lenient_judge.jsonl; batch id in lenient_judge_batch.json.
"""
from __future__ import annotations

import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lenient_live as L  # noqa: E402

MODEL = "claude-opus-5-5"
DRAFTER = "pld+olifant"
# Judged sets: (lenient rules, sampled references); each set is its own batch.
SETS = {
    "main": (["typical", "rank<=3", "rank<=10", "ratio>=0.5", "ratio>=0.5+norep", "rank<=10+norep"],
             ["sample-T0.7-s0", "sample-T1.0-s0"]),
    "sweep": (["ratio>=0.3", "ratio>=0.2", "ratio>=0.1"], ["sample-T0.3-s0", "sample-T0.5-s0"]),
}
SET = sys.argv[2] if __name__ == "__main__" and len(sys.argv) > 2 else "main"
LENIENT, SAMPLES = SETS[SET]
_SUFFIX = "" if SET == "main" else f"_{SET}"
STATE = L.STUDY / f"lenient_judge_batch{_SUFFIX}.json"
OUT = L.STUDY / f"lenient_judge{_SUFFIX}.jsonl"
KEYS = Path.home() / ".config" / "olifant" / "api-keys.env"

INSTRUCTIONS = """You are judging two responses to the same instruction, written by \
language models. Both responses were cut off at the same length limit (about 300 \
tokens), so an unfinished last sentence is not a fault in either.

Judge which response better carries out the instruction: correct and faithful \
content, fluent and grammatical language, coherence, and no needless repetition. \
For correction instructions, the best response fixes the spelling errors and \
changes nothing else. Say "tie" only if neither is better in any way that matters.

<instruction>
{user}
</instruction>

<response_a>
{a}
</response_a>

<response_b>
{b}
</response_b>"""

SCHEMA = {
    "type": "object",
    "properties": {
        "reason": {"type": "string", "description": "One or two sentences."},
        "winner": {"type": "string", "enum": ["A", "B", "tie"]},
    },
    "required": ["reason", "winner"],
    "additionalProperties": False,
}


def client():
    import anthropic

    m = re.search(r"^ANTHROPIC_API_KEY=['\"]?([^'\"\s]+)", KEYS.read_text(), re.M)
    return anthropic.Anthropic(api_key=m[1])


def pairs():
    """(custom_id, task, prompt_id, condition, order, user, a, b) for every pair."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(L.MODEL)
    prompts = {(p["task"], p["prompt_id"]): p for p in L.load_prompts(10)}
    texts = {}
    for path in (L.OUT, L.STUDY / "lenient_sampling_ref.jsonl"):
        for r in map(json.loads, path.open() if path.exists() else []):
            if r["drafter"] in (DRAFTER, "none") and r["rule"] in LENIENT + SAMPLES:
                texts[(r["task"], r["prompt_id"], r["rule"])] = r["text"]
    out = []
    for (task, pid), p in prompts.items():
        greedy = tok.decode(p["greedy"], skip_special_tokens=True)
        for cond in LENIENT + SAMPLES:
            other = texts.get((task, pid, cond))
            if other is None:
                continue
            j = len(out) // 2
            out.append((f"p{j}-o0", task, pid, cond, "greedy-first", p["user"], greedy, other))
            out.append((f"p{j}-o1", task, pid, cond, "greedy-second", p["user"], other, greedy))
    return out


def submit():
    from anthropic.types.message_create_params import MessageCreateParamsNonStreaming
    from anthropic.types.messages.batch_create_params import Request

    if STATE.exists():
        raise SystemExit(f"batch already submitted: {STATE.read_text()}")
    ps = pairs()
    reqs = [Request(custom_id=cid, params=MessageCreateParamsNonStreaming(
        model=MODEL, max_tokens=8000, output_config={"effort": "medium", "format": {
            "type": "json_schema", "schema": SCHEMA}},
        messages=[{"role": "user", "content": INSTRUCTIONS.format(user=u, a=a, b=b)}]))
        for cid, _, _, _, _, u, a, b in ps]
    batch = client().messages.batches.create(requests=reqs)
    meta = {cid: [t, pid, c, o] for cid, t, pid, c, o, *_ in ps}
    STATE.write_text(json.dumps({"batch_id": batch.id, "pairs": meta}))
    print(f"submitted {len(reqs)} requests as {batch.id}")


def collect():
    state = json.loads(STATE.read_text())
    c = client()
    while (b := c.messages.batches.retrieve(state["batch_id"])).processing_status != "ended":
        print(f"{b.processing_status}: {b.request_counts.processing} processing", flush=True)
        time.sleep(60)
    n_in = n_out = 0
    with OUT.open("w", encoding="utf-8") as f:
        for res in c.messages.batches.results(state["batch_id"]):
            task, pid, cond, order = state["pairs"][res.custom_id]
            row = {"custom_id": res.custom_id, "task": task, "prompt_id": pid,
                   "condition": cond, "order": order, "status": res.result.type}
            if res.result.type == "succeeded":
                msg = res.result.message
                n_in += msg.usage.input_tokens
                n_out += msg.usage.output_tokens
                if msg.stop_reason == "refusal":
                    row["status"] = "refusal"
                else:
                    v = json.loads(next(x.text for x in msg.content if x.type == "text"))
                    # Winner from greedy's point of view: other / greedy / tie.
                    w = v["winner"]
                    greedy_slot = "A" if order == "greedy-first" else "B"
                    row["verdict"] = "tie" if w == "tie" else "greedy" if w == greedy_slot else "other"
                    row["reason"] = v["reason"]
            f.write(json.dumps(row) + "\n")
    print(f"done; {n_in} input, {n_out} output tokens "
          f"(~${(n_in * 4 + n_out * 20) / 2e6:.2f} at batch prices)")


def summary():
    rows = [json.loads(l) for l in OUT.open()]
    by = defaultdict(dict)
    for r in rows:
        by[(r["task"], r["condition"], r["prompt_id"])][r["order"]] = r.get("verdict")
    agg = defaultdict(lambda: defaultdict(int))
    for (task, cond, _), v in by.items():
        a, b = v.get("greedy-first"), v.get("greedy-second")
        if a is None or b is None:
            agg[(task, cond)]["missing"] += 1
            continue
        # Both orders agree -> that verdict; they disagree -> tie (position decided it).
        agg[(task, cond)][a if a == b else "tie"] += 1
        agg[(task, cond)]["consistent"] += a == b
    print("Per prompt, both orders combined: other = lenient/sampled output better, "
          "greedy = greedy better, tie = tie or orders disagree")
    for t in L.TASKS:
        print(f"\n== {t} ==\n{'condition':18s} {'other':>5s} {'tie':>5s} {'greedy':>6s} {'consist':>7s} {'missing':>7s}")
        for cond in LENIENT + SAMPLES:
            a = agg.get((t, cond))
            if a:
                print(f"{cond:18s} {a['other']:5d} {a['tie']:5d} {a['greedy']:6d} "
                      f"{a['consistent']:7d} {a['missing']:7d}")


if __name__ == "__main__":
    {"submit": submit, "collect": collect, "summary": summary}[sys.argv[1]]()
