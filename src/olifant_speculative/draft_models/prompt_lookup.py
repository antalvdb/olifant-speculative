from __future__ import annotations


class PromptLookupDraftModel:
    """Draft by copying from the prompt itself (prompt-lookup decoding).

    Finds the most recent earlier occurrence of the last `ngram` context
    tokens inside the running sequence and proposes the k tokens that
    followed it. Free (no model, no training) and very strong on tasks whose
    output largely copies the input, such as constrained sentence rewrites.
    Serves as the baseline any learned draft model must beat on such tasks.
    """

    def __init__(self, ngram: int = 3) -> None:
        self.ngram = ngram

    @property
    def name(self) -> str:
        return f"prompt-lookup-{self.ngram}"

    def draft_ids(self, context_ids: list[int], k: int) -> list[int]:
        n = self.ngram
        if len(context_ids) <= n:
            return []
        tail = context_ids[-n:]
        # Search right-to-left for the most recent earlier match.
        for start in range(len(context_ids) - n - 1, -1, -1):
            if context_ids[start : start + n] == tail:
                cont = context_ids[start + n : start + n + k]
                if cont:
                    return cont
        return []
