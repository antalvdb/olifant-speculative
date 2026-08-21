from __future__ import annotations

import logging
from dataclasses import dataclass, field

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .verifier import VerifierOutput, VerifierToken

logger = logging.getLogger(__name__)


class LocalVerifier:
    """Loads a causal LM locally for true speculative-decoding batch verification.

    Two key methods:
      - generate()       — sequential greedy generation, compatible with
                           OllamaVerifier.generate() for reference production.
      - verify_batch()   — single forward pass over context + k draft tokens.
                           Returns accepted token IDs + one correction token.
                           This is the operation that makes speculative decoding fast:
                           k+1 tokens for the cost of one forward pass.
    """

    def __init__(
        self,
        model_name: str = "mistralai/Mistral-7B-v0.1",
        device: str | None = None,
        torch_dtype: torch.dtype = torch.float16,
    ) -> None:
        if device is None:
            if torch.cuda.is_available():
                device = "cuda"
            elif torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
                torch_dtype = torch.float32  # MPS/CUDA fp16 is fine; CPU fp32 is safer
        self.device = device

        logger.info("Loading verifier model %s on %s (%s)…", model_name, device, torch_dtype)
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device,
        )
        self._model.eval()
        logger.info("Verifier model loaded.")

    # ── public interface ──────────────────────────────────────────────────────

    @property
    def tokenizer(self) -> AutoTokenizer:
        return self._tokenizer

    def generate(self, prompt: str, num_predict: int) -> VerifierOutput:
        """Sequential greedy generation — same interface as OllamaVerifier.generate()."""
        inputs = self._tokenizer(prompt, return_tensors="pt").to(self.device)
        n_prompt = inputs["input_ids"].shape[1]

        with torch.no_grad():
            output_ids = self._model.generate(
                **inputs,
                max_new_tokens=num_predict,
                do_sample=False,
                temperature=1.0,
                pad_token_id=self._tokenizer.eos_token_id,
            )

        new_ids = output_ids[0, n_prompt:]
        tokens: list[VerifierToken] = []
        for token_id in new_ids:
            tok_str = self._tokenizer.convert_ids_to_tokens(token_id.item())
            text = tok_str.replace("\u2581", " ") if tok_str else ""
            tokens.append(VerifierToken(text=text))

        return VerifierOutput(tokens=tokens)

    def verify_batch(
        self,
        context_ids: list[int],
        draft_ids: list[int],
    ) -> tuple[list[int], int]:
        """Single forward pass: context + draft tokens → accept/reject.

        The verifier predicts each position autoregressively:
          logits[i]  →  greedy prediction for token at position i+1

        So logits[len(context)-1]  checks draft_ids[0],
           logits[len(context)+j-1] checks draft_ids[j].
        If all k draft tokens are accepted, logits[len(context)+k-1] gives
        a free (k+1)-th token at no extra cost.

        Returns:
          accepted  — list of accepted token IDs (may be empty)
          correction — next token from the verifier (replaces first rejection or
                       extends the sequence when all draft tokens are accepted)
        """
        full_ids = torch.tensor(
            context_ids + draft_ids, dtype=torch.long, device=self.device
        ).unsqueeze(0)  # [1, ctx_len + k]

        with torch.no_grad():
            logits = self._model(full_ids).logits[0]  # [ctx_len + k, vocab]

        ctx_len = len(context_ids)
        accepted: list[int] = []
        for j, draft_id in enumerate(draft_ids):
            predicted_id = int(logits[ctx_len - 1 + j].argmax())
            if predicted_id == draft_id:
                accepted.append(draft_id)
            else:
                return accepted, predicted_id

        # All k draft tokens accepted — bonus token is free.
        correction = int(logits[ctx_len - 1 + len(draft_ids)].argmax())
        return accepted, correction
