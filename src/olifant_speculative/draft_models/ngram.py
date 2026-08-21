from __future__ import annotations

from collections import defaultdict

from .base import DraftModel, DraftToken


class NgramDraftModel:
    """Word-level sliding-window n-gram draft model.

    Builds a frequency table from the entire prompt context, then
    greedily extends by the most frequent continuation. Operates at
    whitespace-delimited word level; token texts include a leading space
    so they can be concatenated cleanly with the prompt.
    """

    def __init__(self, n: int = 4) -> None:
        self.n = n  # context window size (n-1 words as key, 1 as value)

    @property
    def name(self) -> str:
        return f"ngram-{self.n}"

    def draft(self, prompt: str, n_tokens: int) -> list[DraftToken]:
        words = prompt.split()
        if len(words) < 2:
            return []

        # Build frequency table for all orders 1..n
        table: dict[tuple[str, ...], dict[str, int]] = defaultdict(
            lambda: defaultdict(int)
        )
        for order in range(1, self.n + 1):
            for i in range(len(words) - order):
                key = tuple(words[i : i + order])
                table[key][words[i + order]] += 1

        # Greedily extend
        draft_tokens: list[DraftToken] = []
        context = words[:]

        for _ in range(n_tokens):
            drafted = False
            for length in range(min(self.n, len(context)), 0, -1):
                key = tuple(context[-length:])
                if key in table:
                    next_word = max(table[key], key=table[key].__getitem__)
                    draft_tokens.append(DraftToken(text=" " + next_word, logprob=0.0))
                    context.append(next_word)
                    drafted = True
                    break
            if not drafted:
                break

        return draft_tokens
