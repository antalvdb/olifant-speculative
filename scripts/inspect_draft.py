#!/usr/bin/env python3
"""
Inspect Olifant draft tokens vs Ollama verifier tokens for a given prompt.

Usage:
    python scripts/inspect_draft.py "Your prompt here"
    python scripts/inspect_draft.py "Your prompt here" --k 8
    python scripts/inspect_draft.py "Your prompt here" --model mistral --olifant-model models/olifant-mistral
"""
import argparse
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from olifant_speculative.draft_models.olifant import OlifantDraftModel
from olifant_speculative.verifier import OllamaVerifier

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect Olifant draft vs Ollama tokens")
    parser.add_argument("prompt", help="Prompt to draft from")
    parser.add_argument("--k", type=int, default=5, help="Number of draft tokens (default: 5)")
    parser.add_argument("--model", default="mistral", help="Ollama model (default: mistral)")
    parser.add_argument(
        "--olifant-model", default="models/olifant-mistral",
        help="Olifant model dir or HF repo (default: models/olifant-mistral)",
    )
    parser.add_argument(
        "--olifant-tokenizer", default="mistralai/Mistral-7B-v0.1",
        help="Tokenizer for HF mode (default: mistralai/Mistral-7B-v0.1)",
    )
    parser.add_argument(
        "--host", default="http://localhost:11434", help="Ollama host (default: http://localhost:11434)",
    )
    args = parser.parse_args()

    print(f"\nPrompt: {repr(args.prompt)}\n")

    # ── Olifant draft ─────────────────────────────────────────────────────────
    print("Loading Olifant draft model...")
    drafter = OlifantDraftModel(
        model_name=args.olifant_model,
        tokenizer_name=args.olifant_tokenizer,
    )
    draft_tokens = drafter.draft(args.prompt, n_tokens=args.k)

    print(f"\n{'─'*50}")
    print(f"OLIFANT DRAFT  (k={args.k})")
    print(f"{'─'*50}")
    for i, t in enumerate(draft_tokens):
        print(f"  [{i}]  repr={repr(t.text):<30}  logprob={t.logprob:.3f}")
    draft_text = "".join(t.text for t in draft_tokens)
    print(f"\n  joined: {repr(draft_text)}")

    # ── Ollama verifier ───────────────────────────────────────────────────────
    print(f"\n{'─'*50}")
    print(f"OLLAMA TOKENS  (num_predict={args.k + 1})")
    print(f"{'─'*50}")
    verifier = OllamaVerifier(model=args.model, host=args.host)
    verifier_out = verifier.generate(args.prompt, num_predict=args.k + 1)

    for i, t in enumerate(verifier_out.tokens):
        print(f"  [{i}]  repr={repr(t.text):<30}  logprob={t.logprob}")
    verifier_text = "".join(t.text for t in verifier_out.tokens[:args.k])
    print(f"\n  joined (first {args.k}): {repr(verifier_text)}")

    # ── Comparison ────────────────────────────────────────────────────────────
    print(f"\n{'─'*50}")
    print("TOKEN-BY-TOKEN MATCH")
    print(f"{'─'*50}")
    n_compare = min(len(draft_tokens), len(verifier_out.tokens))
    n_accepted = 0
    for i in range(n_compare):
        d = draft_tokens[i].text
        v = verifier_out.tokens[i].text
        match = "✓" if d == v else "✗"
        print(f"  [{i}]  {match}  draft={repr(d):<25}  ollama={repr(v)}")
        if d == v:
            n_accepted += 1
        else:
            break

    print(f"\n  Accepted: {n_accepted}/{args.k}  "
          f"(acceptance rate: {n_accepted/args.k:.0%})")

    drafter._timbl.close() if hasattr(drafter, "_timbl") else None


if __name__ == "__main__":
    main()
