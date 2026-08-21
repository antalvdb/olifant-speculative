from typing import NamedTuple, Protocol, runtime_checkable


class DraftToken(NamedTuple):
    """A single token proposed by a draft model."""
    text: str        # raw text of the token (may include leading space)
    logprob: float   # log-probability under the draft model (0.0 if unavailable)


@runtime_checkable
class DraftModel(Protocol):
    """Protocol that all draft models must satisfy."""

    @property
    def name(self) -> str:
        """Human-readable identifier used in benchmark output."""
        ...

    def draft(self, prompt: str, n_tokens: int) -> list[DraftToken]:
        """Generate up to n_tokens draft tokens continuing prompt.

        Returns fewer than n_tokens if the model cannot continue
        (e.g. n-gram has no matching context). Never raises.
        """
        ...
