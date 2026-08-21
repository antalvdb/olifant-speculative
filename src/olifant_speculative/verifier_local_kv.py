from __future__ import annotations

import logging
from typing import Union

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import DynamicCache

logger = logging.getLogger(__name__)

KVCache = Union[DynamicCache, tuple[tuple[torch.Tensor, torch.Tensor], ...]]


class KVLocalVerifier:
    """Local verifier that maintains a KV cache across speculative-decoding steps.

    Unlike LocalVerifier (which re-processes the full context on every step),
    this class keeps past_key_values between steps so each forward pass only
    covers the new tokens (k draft tokens + 1 correction).

    Core API used by KVSpeculativeDecoder:
      prefill(context_ids)
          → (past_kv, last_logits)
            past_kv     : KV cache for all context positions
            last_logits : logits at the last context position (predicts pos n)

      verify_and_advance(draft_ids, past_kv, last_logits)
          → (accepted_ids, correction_id, new_past_kv, new_last_logits)
            new_past_kv / new_last_logits are ready for the next step.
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
                torch_dtype = torch.float32
        self.device = device

        logger.info(
            "Loading KV verifier model %s on %s (%s)…", model_name, device, torch_dtype
        )
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch_dtype,
            device_map=device,
        )
        self._model.eval()
        logger.info("KV verifier model loaded.")

    @property
    def tokenizer(self) -> AutoTokenizer:
        return self._tokenizer

    # ── public ───────────────────────────────────────────────────────────────

    def prefill(self, context_ids: list[int]) -> tuple[KVCache, torch.Tensor]:
        """Process the full prompt once and return the initial KV state."""
        ids = torch.tensor(context_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        with torch.no_grad():
            out = self._model(ids, past_key_values=DynamicCache(), use_cache=True)
        return out.past_key_values, out.logits[0, -1]

    def verify_and_advance(
        self,
        draft_ids: list[int],
        past_kv: KVCache,
        last_logits: torch.Tensor,
    ) -> tuple[list[int], int, KVCache, torch.Tensor]:
        """Verify k draft tokens against the verifier, advance the KV state.

        Uses last_logits (free from the previous step) to check draft_ids[0]
        without a forward pass.  Only performs the k-token forward pass when at
        least the first draft token is accepted.

        Returns:
          accepted        — list of accepted token IDs (may be empty)
          correction      — verifier's own token at the first mismatch (or k+1-th)
          new_past_kv     — KV cache through the correction token
          new_last_logits — logits predicting the token after correction
        """
        predicted_first = int(last_logits.argmax())

        if predicted_first != draft_ids[0]:
            # First draft token rejected — no k-token forward pass needed.
            return self._extend([], predicted_first, past_kv)

        # draft_ids[0] accepted; forward pass over all k draft tokens.
        # Read n BEFORE the forward pass: DynamicCache is updated in-place by the
        # model, so _kv_length(past_kv) would return the wrong value afterwards.
        n = _kv_length(past_kv)
        ids = torch.tensor(draft_ids, dtype=torch.long, device=self.device).unsqueeze(0)
        with torch.no_grad():
            out = self._model(ids, past_key_values=past_kv, use_cache=True)
        # out.logits[0, j] predicts position n+j+1, verifying draft_ids[j+1]
        # out.logits[0, -1] is the free (k+1)-th token if all k are accepted.

        accepted = [draft_ids[0]]

        for j in range(1, len(draft_ids)):
            predicted = int(out.logits[0, j - 1].argmax())
            if predicted != draft_ids[j]:
                trimmed = _trim_kv(out.past_key_values, n + j)
                return self._extend(accepted, predicted, trimmed)
            accepted.append(draft_ids[j])

        # All k draft tokens accepted — free correction from the last logit.
        correction = int(out.logits[0, -1].argmax())
        return self._extend(accepted, correction, out.past_key_values)

    def generate(self, prompt: str, num_predict: int):
        """Sequential greedy generation using KV cache (for reference production)."""
        from .verifier import VerifierOutput, VerifierToken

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
        tokens = []
        for token_id in new_ids:
            tok_str = self._tokenizer.convert_ids_to_tokens(token_id.item())
            text = tok_str.replace("▁", " ") if tok_str else ""
            tokens.append(VerifierToken(text=text))
        return VerifierOutput(tokens=tokens)

    # ── private ───────────────────────────────────────────────────────────────

    def _extend(
        self,
        accepted: list[int],
        correction: int,
        past_kv: KVCache,
    ) -> tuple[list[int], int, KVCache, torch.Tensor]:
        """Append correction token to KV cache, return updated state."""
        ids = torch.tensor([[correction]], dtype=torch.long, device=self.device)
        with torch.no_grad():
            out = self._model(ids, past_key_values=past_kv, use_cache=True)
        return accepted, correction, out.past_key_values, out.logits[0, -1]


# ── helpers ───────────────────────────────────────────────────────────────────

def _kv_length(past_kv: KVCache) -> int:
    """Return the number of token positions currently in the cache."""
    if isinstance(past_kv, DynamicCache):
        return past_kv.get_seq_length()
    return past_kv[0][0].shape[2]


def _trim_kv(past_kv: KVCache, length: int) -> KVCache:
    """Slice the cache to the first `length` positions.

    Causal attention guarantees KV[i] only depends on tokens 0..i, so trimming
    is equivalent to recomputing from scratch on the truncated sequence.
    """
    if isinstance(past_kv, DynamicCache):
        # transformers >= 5 stores per-layer tensors in .layers[i].keys/.values;
        # transformers 4.x in parallel .key_cache/.value_cache lists.
        if hasattr(past_kv, "layers"):
            layer_tensors = [(layer.keys, layer.values) for layer in past_kv.layers]
        else:
            layer_tensors = list(zip(past_kv.key_cache, past_kv.value_cache))
        trimmed = DynamicCache()
        for idx, (k, v) in enumerate(layer_tensors):
            # .clone() instead of a view: releases the original large tensor
            # so MPS memory isn't held hostage across generation steps.
            trimmed.update(
                k[:, :, :length, :].clone(), v[:, :, :length, :].clone(), idx
            )
        return trimmed
    return tuple(
        (k[:, :, :length, :].clone(), v[:, :, :length, :].clone())
        for k, v in past_kv
    )
