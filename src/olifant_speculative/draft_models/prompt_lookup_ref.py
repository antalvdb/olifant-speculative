"""Prompt lookup decoding baseline (Saxena, 2023), for the ARR rebuttal comparison.

Mirrors the reference `find_candidate_pred_tokens`
(https://github.com/apoorvumang/prompt-lookup-decoding): take the last n tokens
of the running sequence (prompt plus everything generated so far), search the
sequence for an exact occurrence of that n-gram, and propose the k tokens that
followed it; back off from max_ngram to 1. The reference's two validity
conditions are kept verbatim: the continuation must be a full k tokens
(`end <= length`) and the match must not be the query itself
(`start < length - n`).

The reference iterates matches in index order and returns the first valid one,
i.e. the EARLIEST occurrence. `match="recent"` is the identical procedure with
the match order reversed, so the two variants differ in recency and nothing else.
"""
from __future__ import annotations


class PromptLookupRefDraftModel:
    def __init__(self, max_ngram: int = 3, match: str = "earliest") -> None:
        if match not in ("earliest", "recent"):
            raise ValueError(f"match must be 'earliest' or 'recent', got {match!r}")
        self.max_ngram = max_ngram
        self.match = match

    @property
    def name(self) -> str:
        return f"pld-{self.match}-{self.max_ngram}"

    def draft_ids(self, context_ids: list[int], k: int) -> list[int]:
        length = len(context_ids)
        for n in range(min(self.max_ngram, length), 0, -1):
            tail = context_ids[-n:]
            first = tail[0]
            starts = range(length - n + 1)
            if self.match == "recent":
                starts = reversed(starts)
            for idx in starts:
                if context_ids[idx] != first or context_ids[idx : idx + n] != tail:
                    continue
                start = idx + n
                end = start + k
                if end <= length and start < length - n:
                    return context_ids[start:end]
        return []


class GatedPromptLookupDraftModel(PromptLookupRefDraftModel):
    """Prompt lookup (most recent match) with an abstention gate.

    A lookup-side analogue of session memory's confidence gate, to test whether
    selective drafting alone buys the energy saving. Two gates, usable together:

    min_ngram   only draft on a match of at least this order (no backoff below it)
    agreement   at the matched order, look at every valid occurrence of the
                n-gram; draft only if the share of the most common next token is
                at least this value, and then copy from the most recent
                occurrence that continues with that token. Compare
                SessionNgramMemory._confidence, which gates on 1 minus the
                normalised entropy of the same next-token distribution.
    """

    def __init__(self, max_ngram: int = 3, min_ngram: int = 1,
                 agreement: float = 0.0) -> None:
        super().__init__(max_ngram, "recent")
        self.min_ngram = min_ngram
        self.agreement = agreement

    @property
    def name(self) -> str:
        return f"pld-gated-n{self.min_ngram}-a{self.agreement:g}"

    def draft_ids(self, context_ids: list[int], k: int) -> list[int]:
        length = len(context_ids)
        for n in range(min(self.max_ngram, length), self.min_ngram - 1, -1):
            tail = context_ids[-n:]
            first = tail[0]
            starts = []  # continuation start positions, most recent first
            for idx in range(length - n, -1, -1):
                if context_ids[idx] != first or context_ids[idx : idx + n] != tail:
                    continue
                start = idx + n
                if start + k <= length and start < length - n:
                    starts.append(start)
            if not starts:
                continue
            if self.agreement > 0.0:
                counts: dict[int, int] = {}
                for s in starts:
                    counts[context_ids[s]] = counts.get(context_ids[s], 0) + 1
                top = max(counts, key=counts.get)
                if counts[top] / len(starts) < self.agreement:
                    continue
                start = next(s for s in starts if context_ids[s] == top)
            else:
                start = starts[0]
            return context_ids[start : start + k]
        return []
