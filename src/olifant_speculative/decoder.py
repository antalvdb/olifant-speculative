from __future__ import annotations

import time
from dataclasses import dataclass

from .draft_models.base import DraftModel, DraftToken
from .verifier import OllamaVerifier, VerifierOutput, VerifierToken


@dataclass
class GenerationResult:
    """Output of one SpeculativeDecoder.generate() call."""

    text: str
    n_steps: int
    n_tokens_generated: int
    n_draft_tokens_proposed: int
    n_draft_tokens_accepted: int
    wall_time_seconds: float
    # Optional per-step trace: (generated_tokens_before_step, n_proposed,
    # n_accepted) per speculative step. None for plain decoding or decoders
    # that do not record it.
    steps: list | None = None
    # Optional per-step cumulative wall-clock (seconds since generation start),
    # parallel to `steps`; used for speedup-vs-length analysis.
    step_times: list | None = None

    @property
    def tokens_per_second(self) -> float:
        return self.n_tokens_generated / max(self.wall_time_seconds, 1e-9)

    @property
    def acceptance_rate(self) -> float:
        if self.n_draft_tokens_proposed == 0:
            return 0.0
        return self.n_draft_tokens_accepted / self.n_draft_tokens_proposed

    @property
    def mean_accepted_length(self) -> float:
        if self.n_steps == 0:
            return 0.0
        return self.n_draft_tokens_accepted / self.n_steps


class SpeculativeDecoder:
    """Greedy speculative decoding loop.

    Algorithm per step:
      1. draft_model generates k tokens.
      2. OllamaVerifier generates k+1 tokens (greedy, temp=0) from the same context.
      3. Character-level LCP of joined draft vs verifier text determines n_accepted.
      4. Append n_accepted draft tokens + verifier correction token to context.

    When draft_model is None (plain baseline), each step calls the verifier
    for exactly 1 token.
    """

    def __init__(
        self,
        draft_model: DraftModel | None,
        verifier: OllamaVerifier,
        k: int = 5,
    ) -> None:
        self.draft_model = draft_model
        self.verifier = verifier
        self.k = k

    # ── public ───────────────────────────────────────────────────────────────

    def generate(self, prompt: str, max_tokens: int) -> GenerationResult:
        context = prompt
        generated_text = ""
        n_steps = n_generated = n_proposed = n_accepted = 0
        t0 = time.perf_counter()

        while n_generated < max_tokens:
            remaining = max_tokens - n_generated

            if self.draft_model is None:
                # Plain mode — one Ollama token per step.
                out = self.verifier.generate(context, num_predict=1)
                tok = out.tokens[0].text if out.tokens else ""
                generated_text += tok
                context += tok
                n_generated += 1
                n_steps += 1
                continue

            # Draft phase.
            k = min(self.k, remaining)
            draft_tokens = self.draft_model.draft(context, k)

            if not draft_tokens:
                # Fallback — draft model returned nothing.
                out = self.verifier.generate(context, num_predict=1)
                tok = out.tokens[0].text if out.tokens else ""
                generated_text += tok
                context += tok
                n_generated += 1
                n_steps += 1
                continue

            # Verify phase.
            verify_out = self.verifier.generate(
                context, num_predict=len(draft_tokens) + 1
            )

            step_accepted, correction = self._accept(draft_tokens, verify_out)
            accepted_text = "".join(t.text for t in draft_tokens[:step_accepted])
            new_text = accepted_text + correction

            generated_text += new_text
            context += new_text
            n_proposed += len(draft_tokens)
            n_accepted += step_accepted
            n_generated += step_accepted + 1  # accepted + correction token
            n_steps += 1

        return GenerationResult(
            text=generated_text,
            n_steps=n_steps,
            n_tokens_generated=n_generated,
            n_draft_tokens_proposed=n_proposed,
            n_draft_tokens_accepted=n_accepted,
            wall_time_seconds=time.perf_counter() - t0,
        )

    # ── private ──────────────────────────────────────────────────────────────

    @staticmethod
    def _accept(
        draft_tokens: list[DraftToken],
        verifier_output: VerifierOutput,
    ) -> tuple[int, str]:
        """Return (n_accepted, correction_text).

        Tokenizer-agnostic: joins draft and verifier texts into strings,
        finds the character-level longest common prefix, then counts how many
        complete draft tokens fit within that prefix.
        """
        if not verifier_output.tokens:
            return 0, ""

        draft_joined = "".join(t.text for t in draft_tokens)
        n = len(draft_tokens)
        verifier_joined = "".join(t.text for t in verifier_output.tokens[:n])

        # Character-level LCP.
        lcp = 0
        for a, b in zip(draft_joined, verifier_joined):
            if a == b:
                lcp += 1
            else:
                break

        # Count complete draft tokens within LCP.
        n_accepted = 0
        char_count = 0
        for tok in draft_tokens:
            if char_count + len(tok.text) <= lcp:
                char_count += len(tok.text)
                n_accepted += 1
            else:
                break

        # Correction token: next verifier token after the accepted ones.
        correction = (
            verifier_output.tokens[n_accepted].text
            if n_accepted < len(verifier_output.tokens)
            else ""
        )

        return n_accepted, correction
