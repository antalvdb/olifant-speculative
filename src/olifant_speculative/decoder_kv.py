from __future__ import annotations

import logging
import time

import torch

from .decoder import GenerationResult
from .verifier_local_kv import KVLocalVerifier

logger = logging.getLogger(__name__)


class KVSpeculativeDecoder:
    """Speculative decoding with a persistent KV cache.

    Each speculative step:
      1. last_logits (free from the previous step) verifies draft_ids[0] without
         a forward pass.
      2. If accepted, one forward pass over all k draft tokens verifies the rest
         and updates the KV cache.
      3. The correction token is appended with a single 1-token forward pass,
         which also produces last_logits for the next step.

    Total forward passes per step: 1 (rejection at step 0) or 2 (any acceptance).
    Each pass covers at most k+1 tokens — far cheaper than re-processing the full
    context on every step as in TrueSpeculativeDecoder.

    When draft_model is None, the decoder runs plain autoregressive generation
    using the KV cache (one 1-token forward pass per token).
    """

    def __init__(
        self,
        draft_model,
        verifier: KVLocalVerifier,
        k: int = 5,
    ) -> None:
        self.draft_model = draft_model
        self.verifier = verifier
        self.k = k

    # ── public ───────────────────────────────────────────────────────────────

    def generate(self, prompt: str, max_tokens: int) -> GenerationResult:
        tok = self.verifier.tokenizer
        context_ids: list[int] = tok.encode(prompt, add_special_tokens=True)
        n_prompt = len(context_ids)

        n_steps = n_generated = n_proposed = n_accepted = 0
        steps: list[tuple[int, int, int]] = []
        step_times: list[float] = []
        t0 = time.perf_counter()

        past_kv, last_logits = self.verifier.prefill(context_ids)

        while n_generated < max_tokens:
            remaining = max_tokens - n_generated

            if self.draft_model is None:
                correction = int(last_logits.argmax())
                context_ids.append(correction)
                n_generated += 1
                n_steps += 1
                ids = torch.tensor([[correction]], dtype=torch.long,
                                   device=self.verifier.device)
                with torch.no_grad():
                    out = self.verifier._model(ids, past_key_values=past_kv,
                                               use_cache=True)
                past_kv, last_logits = out.past_key_values, out.logits[0, -1]
                steps.append((n_generated - 1, 0, 0))
                step_times.append(time.perf_counter() - t0)
                if correction == tok.eos_token_id:
                    break
                continue

            k = min(self.k, remaining)
            draft_ids = self._get_draft_ids(context_ids, k)

            if not draft_ids:
                # Draft returned nothing — emit one token from last_logits.
                steps.append((n_generated, 0, 0))
                correction = int(last_logits.argmax())
                context_ids.append(correction)
                n_generated += 1
                n_steps += 1
                ids = torch.tensor([[correction]], dtype=torch.long,
                                   device=self.verifier.device)
                with torch.no_grad():
                    out = self.verifier._model(ids, past_key_values=past_kv,
                                               use_cache=True)
                past_kv, last_logits = out.past_key_values, out.logits[0, -1]
                step_times.append(time.perf_counter() - t0)
                if correction == tok.eos_token_id:
                    break
                continue

            steps.append((n_generated, len(draft_ids), -1))
            accepted, correction, past_kv, last_logits = (
                self.verifier.verify_and_advance(draft_ids, past_kv, last_logits)
            )
            steps[-1] = (steps[-1][0], steps[-1][1], len(accepted))

            context_ids.extend(accepted)
            context_ids.append(correction)
            n_proposed += len(draft_ids)
            n_accepted += len(accepted)
            n_generated += len(accepted) + 1
            n_steps += 1
            step_times.append(time.perf_counter() - t0)

            if correction == tok.eos_token_id:
                break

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
            steps=steps or None,
            step_times=step_times or None,
        )

    # ── private ───────────────────────────────────────────────────────────────

    def _get_draft_ids(self, context_ids: list[int], k: int) -> list[int]:
        if hasattr(self.draft_model, "draft_ids"):
            return self.draft_model.draft_ids(context_ids, k)
        tok = self.verifier.tokenizer
        prompt_so_far = tok.decode(context_ids, skip_special_tokens=True)
        draft_tokens = self.draft_model.draft(prompt_so_far, k)
        ids: list[int] = []
        for dt in draft_tokens:
            sub = tok.encode(dt.text, add_special_tokens=False)
            if sub:
                ids.append(sub[0])
        return ids
