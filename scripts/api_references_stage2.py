"""Stage 2, step 1: greedy cloud references for the offline replay.

Generates one greedy (top_k=1; temperature 0 alone is not greedy on this
endpoint, see Stage 1) continuation per prompt from the Hetzner inference API
(Qwen3.6-35B-A3B-FP8), and stores the prompt and output as the server's own
token strings, so the replay can run drafters on exactly the verifier's units:

  general_text  WikiText-103 test, 50-word prefix, "continue the text"
  legal         EUR-Lex test, 50-word prefix, "continue the text"
  rewrite       WikiText-103 test, 250-word passage, "rewrite in plain language"
                (copy-heavy: the output largely reuses the input)
  correct_en    WikiText-103 test, 150-word passage with seeded typos in ~8% of
                words, "correct the spelling, change nothing else" (near-verbatim)
  correct_nl    the same on Dutch Wikipedia paragraphs, Dutch instruction

Same prompts as the ARR experiments for general_text and legal (first 30 of
each loader). Resumable: prompts already in the output file are skipped.

    HETZNER_API_KEY=... python scripts/api_references_stage2.py [--n 30] [--max-tokens 500]

Output: results/api_probe/stage2_refs_hetzner.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import api_latency_stage1 as s1  # noqa: E402  (pacing, retries, endpoint constants)
from olifant_speculative.benchmark.datasets import (  # noqa: E402
    load_general_text_prompts,
    load_legal_prompts,
)

OUT = ROOT / "results" / "api_probe" / "stage2_refs_hetzner.jsonl"
CONTINUE = ("Continue the following text for several paragraphs. Write only the "
            "continuation.\n\n")
REWRITE = ("Rewrite the following passage in plain, simple language. Keep all "
           "facts and names. Write only the rewritten passage.\n\n")
CORRECT = {
    "en": ("Correct the spelling errors in the following text. Change nothing "
           "else. Write only the corrected text.\n\n"),
    "nl": ("Corrigeer de spelfouten in de volgende tekst. Verander verder niets. "
           "Schrijf alleen de gecorrigeerde tekst.\n\n"),
}
CORPUS_NL = ROOT / "data" / "dutch_wiki.txt"
TYPO_RATE = 0.08


def add_typos(text, seed):
    """Inject one character edit into about TYPO_RATE of the words of 4+ letters."""
    rnd = random.Random(seed)
    words = text.split(" ")
    for i, w in enumerate(words):
        if len(w) < 4 or not w.isalpha() or rnd.random() >= TYPO_RATE:
            continue
        j = rnd.randrange(1, len(w) - 1)
        op = rnd.choice(["swap", "drop", "double", "replace"])
        if op == "swap":
            w = w[:j] + w[j + 1] + w[j] + w[j + 2:]
        elif op == "drop":
            w = w[:j] + w[j + 1:]
        elif op == "double":
            w = w[:j] + w[j] + w[j:]
        else:
            w = w[:j] + rnd.choice("abcdefghijklmnopqrstuvwxyz") + w[j + 1:]
        words[i] = w
    return " ".join(words)


def dutch_passages(n, words=150, seed=0):
    """n Dutch Wikipedia paragraphs of at least `words` words, cut to that length."""
    rnd = random.Random(seed)
    size = CORPUS_NL.stat().st_size
    out = []
    with CORPUS_NL.open("rb") as f:
        while len(out) < n:
            off = rnd.randrange(0, size - 200_000)
            f.seek(off)
            chunk = f.read(200_000).decode("utf-8", errors="ignore").split("\n")[1:-1]
            para = next((l for l in chunk if len(l.split()) >= words), None)
            if para:
                out.append((f"nlwiki-{off}", " ".join(para.split()[:words])))
    return out


def prompt_sets(n, tasks):
    sets = []
    if "correct_en" in tasks:
        src = load_general_text_prompts(n=3 * n, prefix_words=150)[2 * n:]
        sets += [("correct_en", p.id, CORRECT["en"] + add_typos(p.text, i))
                 for i, p in enumerate(src)]
    if "correct_nl" in tasks:
        sets += [("correct_nl", pid, CORRECT["nl"] + add_typos(t, i))
                 for i, (pid, t) in enumerate(dutch_passages(n))]
    if not {"general_text", "legal", "rewrite"} & set(tasks):
        return sets
    gen = load_general_text_prompts(n=n)
    legal = load_legal_prompts(n=n)
    # Rewrite sources: the next n WikiText passages, long enough for 250 words.
    long = load_general_text_prompts(n=2 * n, prefix_words=250)[n:]
    return ([("general_text", p.id, CONTINUE + p.text) for p in gen]
            + [("legal", p.id, CONTINUE + p.text) for p in legal]
            + [("rewrite", p.id, REWRITE + p.text) for p in long]
            + sets)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--max-tokens", type=int, default=500)
    ap.add_argument("--tasks", nargs="+",
                    default=["general_text", "legal", "rewrite", "correct_en", "correct_nl"])
    args = ap.parse_args()
    base, key_env, model = s1.HETZNER
    hz = {"Authorization": f"Bearer {os.environ[key_env]}"}
    done = set()
    if OUT.exists():
        done = {(r["task"], r["prompt_id"]) for r in map(json.loads, OUT.open())}
    todo = [p for p in prompt_sets(args.n, args.tasks) if (p[0], p[1]) not in done]
    print(f"{len(todo)} prompts to generate ({len(done)} done)", flush=True)
    for i, (task, pid, user) in enumerate(todo):
        body = {"model": model, "temperature": 0, "top_k": 1, "max_tokens": args.max_tokens,
                "messages": [{"role": "user", "content": user}],
                "logprobs": True, "top_logprobs": 1, "prompt_logprobs": 0, **s1.NO_THINK}
        r = s1.request(base + "/chat/completions", hz, body)
        j = r.get("json")
        if not j:
            print(f"  {task} {pid}: FAILED {r.get('status')} {r.get('error', '')[:120]}", flush=True)
            continue
        ch = j["choices"][0]
        gen_tokens = [t["token"] for t in ch["logprobs"]["content"]]
        # Top-1 margin of the cloud model at each generated position (logprob of
        # the chosen token; with top_k=1 it is the argmax).
        gen_logprobs = [t["logprob"] for t in ch["logprobs"]["content"]]
        pl = s1.prompt_logprobs(j) or []
        prompt_tokens = [next(iter(e.values()))["decoded_token"] for e in pl if e]
        row = {"task": task, "prompt_id": pid, "user": user, "model": j.get("model"),
               "prompt_tokens": prompt_tokens, "gen_tokens": gen_tokens,
               "gen_logprobs": gen_logprobs, "gen_text": ch["message"]["content"],
               "finish_reason": ch.get("finish_reason"), "usage": j.get("usage"),
               "elapsed": r["elapsed"], "bytes_up": r["bytes_up"], "bytes_down": r["bytes_down"],
               "retries": r.get("retries")}
        with OUT.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  [{i + 1}/{len(todo)}] {task} {pid}: {len(gen_tokens)} tok, "
              f"{r['elapsed']:.1f} s, {ch.get('finish_reason')}", flush=True)


if __name__ == "__main__":
    main()
