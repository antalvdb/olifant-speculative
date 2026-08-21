from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .base import DraftToken


class NeuralDraftModel:
    """Small causal LM draft model loaded from HuggingFace Hub.

    Default: TinyLlama/TinyLlama-1.1B-Chat-v1.0 (~2.2 GB download).
    Any AutoModelForCausalLM-compatible checkpoint works.
    """

    DEFAULT_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "cpu",
    ) -> None:
        self.model_name = model_name
        self._device = device
        self._tokenizer = AutoTokenizer.from_pretrained(model_name)
        self._model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
        ).to(device)
        self._model.eval()

    @property
    def name(self) -> str:
        return f"neural-{self.model_name.split('/')[-1]}"

    def draft(self, prompt: str, n_tokens: int) -> list[DraftToken]:
        inputs = self._tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        n_prompt_tokens = inputs["input_ids"].shape[1]

        with torch.no_grad():
            output = self._model.generate(
                **inputs,
                max_new_tokens=n_tokens,
                do_sample=False,
                output_scores=True,
                return_dict_in_generate=True,
            )

        generated_ids = output.sequences[0, n_prompt_tokens:]
        scores = output.scores  # tuple of (1, vocab_size) tensors

        draft_tokens: list[DraftToken] = []
        for token_id, score in zip(generated_ids, scores):
            token_str = self._tokenizer.convert_ids_to_tokens(token_id.item())
            text = token_str.replace("\u2581", " ")  # ▁ → space (SentencePiece boundary marker)
            logprob = float(
                torch.log_softmax(score[0], dim=-1)[token_id].item()
            )
            draft_tokens.append(DraftToken(text=text, logprob=logprob))

        return draft_tokens
