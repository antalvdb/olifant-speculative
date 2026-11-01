"""English correction prompts without WikiText's tokenised spacing.

WikiText-103 separates punctuation from words ("day , September 3 , the"),
and Qwen's corrections restore normal spacing, which ends a prompt-lookup copy
run at every site. This writes the correct_en prompts of the edge study as
task `correct_en_plain`: the same passages with the same seeded typos (typos
touch only alphabetic words, so detokenising after seeding keeps them), with
the spacing undone. Also writes the despaced clean sources for scoring.

    python scripts/make_despaced_refs.py
Output: results/api_probe/stage2_refs_correct_en_plain.jsonl
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import api_references_stage2 as s2  # noqa: E402
import lenient_live as L  # noqa: E402

REFS = ROOT / "results" / "api_probe" / "stage2_refs_hetzner.jsonl"
OUT = ROOT / "results" / "api_probe" / "stage2_refs_correct_en_plain.jsonl"


def despace(t):
    """Undo WikiText-103 tokenisation spacing."""
    toks, out, opening = t.split(" "), [], True
    for w in toks:  # straight quotes are separate tokens; opening and closing alternate
        if w == '"':
            out.append('"\x01' if opening else '\x02"')
            opening = not opening
        else:
            out.append(w)
    t = " ".join(out).replace("\x01 ", "").replace(" \x02", "").replace("\x01", "").replace("\x02", "")
    t = re.sub(r" @([-,.])@ ", r"\1", t)
    t = re.sub(r" (n't|'s|'re|'ve|'ll|'d|'m)\b", r"\1", t)
    t = re.sub(r" ([,.;:!?%)\]])", r"\1", t)
    return re.sub(r"([(\[]) ", r"\1", t)


def main():
    clean = L.clean_sources()
    prefix = s2.CORRECT["en"]
    with OUT.open("w") as f:
        for r in map(json.loads, REFS.open()):
            if r["task"] != "correct_en":
                continue
            inp = r["user"][len(prefix):]
            f.write(json.dumps({"task": "correct_en_plain", "prompt_id": r["prompt_id"],
                                "user": prefix + despace(inp),
                                "clean": despace(clean[("correct_en", r["prompt_id"])])}) + "\n")
            f.flush()
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
