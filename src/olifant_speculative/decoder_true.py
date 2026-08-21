from __future__ import annotations

import logging
import time

import torch

from .decoder import GenerationResult
from .verifier_local import LocalVerifier

logger = logging.getLogger(__name__)


class TrueSpeculativeDecoder:
    """Speculative decoding with real batch verification.

    Unlike SpeculativeDecoder (which uses Ollama's sequential API and only
    simulates acceptance), this class performs genuine speculative decoding:

      Per step:
        1. Draft model proposes k token IDs.
        2. LocalVerifier.verify_batch() does ONE forward pass over the full
           context + draft sequence, checking all k positions at once.
        3. Tokens are accepted up to the first mismatch; the verifier's own
           prediction at the mismatch position (or the free k+1-th token when
           all k are accepted) is appended as the correction token.

    This gives a wall-clock speedup whenever acceptance_rate > k/(k+1) because
    the single forward pass replaces what would otherwise be k+1 sequential
    forward passes.

    When draft_model is None, the decoder falls back to plain autoregressive
    generation using the local verifier (one token per forward pass).
    """

    def __init__(
        self,
        draft_model,           # any object with draft_ids(context_ids, k) → list[int]
        verifier: LocalVerifier,
        k: int = 5,
    ) -> None:
        self.draft_model = draft_model
        self.verifier = verifier
        self.k = k

    # ── public ───────────────────────────────────────────────────────────────

    def generate(self, prompt: str, max_tokens: int) -> GenerationResult:
        tok = self.verifier.tokenizer
        context_ids: list[int] = tok.encode(prompt, add_special_tokens=True)

        n_steps = n_generated = n_proposed = n_accepted = 0
        t0 = time.perf_counter()

        while n_generated < max_tokens:
            remaining = max_tokens - n_generated

            if self.draft_model is None:
                # Plain mode — one token per forward pass (no drafting).
                ids_tensor = torch.tensor(
                    context_ids, dtype=torch.long, device=self.verifier.device
                ).unsqueeze(0)
                with torch.no_grad():
                    logits = self.verifier._model(ids_tensor).logits[0, -1]
                correction = int(logits.argmax())
                context_ids.append(correction)
                n_generated += 1
                n_steps += 1
                if correction == tok.eos_token_id:
                    break
                continue

            k = min(self.k, remaining)
            draft_ids = self._get_draft_ids(context_ids, k)

            if not draft_ids:
                # Draft model returned nothing — fall back to one verifier token.
                ids_tensor = torch.tensor(
                    context_ids, dtype=torch.long, device=self.verifier.device
                ).unsqueeze(0)
                with torch.no_grad():
                    logits = self.verifier._model(ids_tensor).logits[0, -1]
                correction = int(logits.argmax())
                context_ids.append(correction)
                n_generated += 1
                n_steps += 1
                if correction == tok.eos_token_id:
                    break
                continue

            accepted, correction = self.verifier.verify_batch(context_ids, draft_ids)

            context_ids.extend(accepted)
            context_ids.append(correction)
            n_proposed += len(draft_ids)
            n_accepted += len(accepted)
            n_generated += len(accepted) + 1
            n_steps += 1

            if correction == tok.eos_token_id:
                break

        # Decode only the generated portion, capped at max_tokens.
        # When all k draft tokens are accepted in the final step the correction
        # token is appended as a bonus, which can push n_generated past max_tokens
        # by up to k. Truncating here keeps output length consistent with plain.
        n_prompt = len(tok.encode(prompt, add_special_tokens=True))
        generated_text = tok.decode(
            context_ids[n_prompt : n_prompt + max_tokens], skip_special_tokens=True
        )

        return GenerationResult(
            text=generated_text,
            n_steps=n_steps,
            n_tokens_generated=n_generated,
            n_draft_tokens_proposed=n_proposed,
            n_draft_tokens_accepted=n_accepted,
            wall_time_seconds=time.perf_counter() - t0,
        )

    # ── private ───────────────────────────────────────────────────────────────

    def _get_draft_ids(self, context_ids: list[int], k: int) -> list[int]:
        """Obtain k draft token IDs from the draft model.

        Prefers the draft model's native draft_ids() method (operates in token
        space).  Falls back to calling draft() (text) and tokenizing the result,
        taking the first token ID from each text fragment.
        """
        if hasattr(self.draft_model, "draft_ids"):
            return self.draft_model.draft_ids(context_ids, k)

        # Text fallback: tokenize each draft token's text and use the first sub-token.
        tok = self.verifier.tokenizer
        prompt_so_far = tok.decode(context_ids, skip_special_tokens=True)
        draft_tokens = self.draft_model.draft(prompt_so_far, k)
        ids: list[int] = []
        for dt in draft_tokens:
            sub = tok.encode(dt.text, add_special_tokens=False)
            if sub:
                ids.append(sub[0])
        return ids
