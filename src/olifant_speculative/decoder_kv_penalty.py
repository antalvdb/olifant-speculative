"""KV-cached speculative decoding with a repetition penalty on the verifier.

Greedy decoding under the CTRL repetition penalty (Keskar et al., 2019), as
implemented by transformers' RepetitionPenaltyLogitsProcessor: every token
already present in the sequence (prompt included) has its logit divided by
theta if positive and multiplied by theta if negative, and the argmax of the
penalised logits is emitted.

Speculative verification stays exact: each draft position is checked against
the argmax of logits penalised with respect to the context *up to that
position* (committed tokens plus the preceding draft tokens), so the emitted
sequence is the penalised greedy sequence, up to the same float16 effects as
the unpenalised decoder. KVSpeculativeDecoder and KVLocalVerifier are left
untouched; this module reuses the verifier's model and cache helpers.
"""
from __future__ import annotations

import time

import torch

from .decoder import GenerationResult
from .verifier_local_kv import KVLocalVerifier, _kv_length, _trim_kv


def penalised_argmax(logits: torch.Tensor, seen: list[int] | set[int], theta: float) -> int:
    """argmax after the CTRL repetition penalty over the tokens in `seen`."""
    scores = logits.float().clone()
    if seen:
        idx = torch.tensor(sorted(seen), dtype=torch.long, device=scores.device)
        s = scores[idx]
        scores[idx] = torch.where(s < 0, s * theta, s / theta)
    return int(scores.argmax())


class PenalizedKVSpeculativeDecoder:
    """KVSpeculativeDecoder with a repetition-penalised greedy verifier."""

    def __init__(self, draft_model, verifier: KVLocalVerifier, k: int = 5,
                 theta: float = 1.2) -> None:
        self.draft_model = draft_model
        self.verifier = verifier
        self.k = k
        self.theta = theta
        self.last_ids: list[int] | None = None  # generated ids of the last call

    def _step(self, token: int, past_kv):
        ids = torch.tensor([[token]], dtype=torch.long, device=self.verifier.device)
        with torch.no_grad():
            out = self.verifier._model(ids, past_key_values=past_kv, use_cache=True)
        return out.past_key_values, out.logits[0, -1]

    def _verify(self, draft: list[int], context: list[int], seen: set[int],
                past_kv, last_logits):
        """Return (accepted, correction, past_kv, last_logits)."""
        theta = self.theta
        if penalised_argmax(last_logits, seen, theta) != draft[0]:
            correction = penalised_argmax(last_logits, seen, theta)
            past_kv, last_logits = self._step(correction, past_kv)
            return [], correction, past_kv, last_logits
        n = _kv_length(past_kv)
        ids = torch.tensor(draft, dtype=torch.long, device=self.verifier.device).unsqueeze(0)
        with torch.no_grad():
            out = self.verifier._model(ids, past_key_values=past_kv, use_cache=True)
        accepted = [draft[0]]
        seen_j = set(seen) | {draft[0]}
        for j in range(1, len(draft)):
            predicted = penalised_argmax(out.logits[0, j - 1], seen_j, theta)
            if predicted != draft[j]:
                past_kv, last_logits = self._step(predicted, _trim_kv(out.past_key_values, n + j))
                return accepted, predicted, past_kv, last_logits
            accepted.append(draft[j])
            seen_j.add(draft[j])
        correction = penalised_argmax(out.logits[0, -1], seen_j, theta)
        past_kv, last_logits = self._step(correction, out.past_key_values)
        return accepted, correction, past_kv, last_logits

    def generate(self, prompt: str, max_tokens: int) -> GenerationResult:
        tok = self.verifier.tokenizer
        context: list[int] = tok.encode(prompt, add_special_tokens=True)
        n_prompt = len(context)
        seen = set(context)
        n_steps = n_generated = n_proposed = n_accepted = 0
        steps: list[tuple[int, int, int]] = []
        step_times: list[float] = []
        t0 = time.perf_counter()
        past_kv, last_logits = self.verifier.prefill(context)

        while n_generated < max_tokens:
            k = min(self.k, max_tokens - n_generated)
            draft = self.draft_model.draft_ids(context, k) if self.draft_model else []
            if not draft:
                token = penalised_argmax(last_logits, seen, self.theta)
                steps.append((n_generated, 0, 0))
                context.append(token); seen.add(token)
                n_generated += 1; n_steps += 1
                past_kv, last_logits = self._step(token, past_kv)
                step_times.append(time.perf_counter() - t0)
                if token == tok.eos_token_id:
                    break
                continue
            accepted, correction, past_kv, last_logits = self._verify(
                draft, context, seen, past_kv, last_logits)
            steps.append((n_generated, len(draft), len(accepted)))
            context.extend(accepted); context.append(correction)
            seen.update(accepted); seen.add(correction)
            n_proposed += len(draft); n_accepted += len(accepted)
            n_generated += len(accepted) + 1; n_steps += 1
            step_times.append(time.perf_counter() - t0)
            if correction == tok.eos_token_id:
                break

        self.last_ids = context[n_prompt:n_prompt + max_tokens]
        return GenerationResult(
            text=tok.decode(self.last_ids, skip_special_tokens=True),
            n_steps=n_steps, n_tokens_generated=n_generated,
            n_draft_tokens_proposed=n_proposed, n_draft_tokens_accepted=n_accepted,
            wall_time_seconds=time.perf_counter() - t0,
            steps=steps or None, step_times=step_times or None,
        )
