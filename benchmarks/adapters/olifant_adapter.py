"""OlifantAttention adapter implementing the Evaluator protocol."""
from __future__ import annotations

import math

from benchmarks.evaluator import EvalResult


class OlifantAdapter:
    """Wraps an OlifantAttention model as a benchmarking Evaluator.

    A single evaluation pass is performed per call to evaluate(); the result
    exposes perplexity, accuracy, and oov_rate all from that single pass.

    Memory components are reset once per sentence via the public
    OlifantAttention.reset_memories() API. Memory updates use the public
    OlifantAttention.update_memories() API. No private attributes are accessed.
    """

    def __init__(self, model) -> None:
        self._model = model
        self._vocab_set: set[str] = set(model.vocab)

    @property
    def name(self) -> str:
        return "OlifantAttention"

    def evaluate(self, sentences: list[list[str]]) -> EvalResult:
        correct = 0
        total = 0
        log_prob_sum = 0.0
        oov_count = 0
        token_count = 0

        for tokens in sentences:
            self._model.reset_memories()
            context: list[str] = []

            for token in tokens:
                token_count += 1
                is_oov = token not in self._vocab_set
                if is_oov:
                    oov_count += 1

                if context:
                    dist = self._model.next_token_dist(context)
                    if dist and not is_oov:
                        pred = max(dist, key=dist.__getitem__)
                        if pred == token:
                            correct += 1
                        prob = dist.get(token, 1e-10)
                        log_prob_sum -= math.log(max(prob, 1e-10))
                        total += 1

                # Update memories via the public API (no private attribute access)
                self._model.update_memories(context, token)
                context.append(token)

        accuracy = correct / total if total > 0 else 0.0
        perplexity = math.exp(log_prob_sum / total) if total > 0 else float("inf")
        oov_rate = oov_count / token_count if token_count > 0 else 0.0
        return EvalResult(perplexity=perplexity, accuracy=accuracy, oov_rate=oov_rate, name=self.name)
