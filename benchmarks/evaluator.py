"""Evaluator protocol and EvalResult for the OlifantAttention paper benchmarks.

All system adapters (OlifantAdapter, KenLMAdapter, MistralMLXAdapter) implement
the Evaluator protocol so that eval_corpus.py can iterate over them uniformly.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable


@dataclass
class EvalResult:
    """Holds all quality metrics for one system on one corpus sample."""
    perplexity: float
    accuracy: Optional[float]  # None for systems where word-level accuracy is not computed
    oov_rate: float
    name: str


@runtime_checkable
class Evaluator(Protocol):
    """Protocol satisfied by any system that can score a list of tokenised sentences."""
    name: str

    def evaluate(self, sentences: list[list[str]]) -> EvalResult:
        """Score sentences and return aggregated metrics.

        Args:
            sentences: List of tokenised sentences; each sentence is a list of
                       whitespace-delimited tokens from the shared vocabulary file.

        Returns:
            EvalResult with perplexity, accuracy (or None), oov_rate, and system name.
        """
        ...
