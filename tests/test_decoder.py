"""
All tests use MockDraftModel and MockVerifier — no Ollama or GPU needed.
"""
import pytest
from olifant_speculative.decoder import SpeculativeDecoder, GenerationResult
from olifant_speculative.draft_models.base import DraftToken
from olifant_speculative.verifier import VerifierOutput, VerifierToken


# ── Test doubles ─────────────────────────────────────────────────────────────

class MockDraftModel:
    def __init__(self, tokens: list[DraftToken]):
        self._tokens = tokens
        self.name = "mock-draft"

    def draft(self, prompt: str, n_tokens: int) -> list[DraftToken]:
        return self._tokens[:n_tokens]


class MockVerifier:
    """Returns pre-scripted VerifierOutputs from a queue."""
    def __init__(self, responses: list[VerifierOutput]):
        self._queue = list(responses)

    def generate(self, prompt: str, num_predict: int) -> VerifierOutput:
        return self._queue.pop(0)


def _vtoks(*texts) -> VerifierOutput:
    return VerifierOutput(
        tokens=[VerifierToken(text=t) for t in texts],
        total_duration_ns=0,
    )


def _dtoks(*texts) -> list[DraftToken]:
    return [DraftToken(text=t, logprob=0.0) for t in texts]


# ── Acceptance logic unit tests ───────────────────────────────────────────────

def test_all_tokens_accepted_plus_bonus():
    """Draft [' The', ' sky', ' is'] all match verifier → 3 accepted + bonus ' blue'."""
    draft = MockDraftModel(_dtoks(" The", " sky", " is"))
    verifier = MockVerifier([_vtoks(" The", " sky", " is", " blue")])
    decoder = SpeculativeDecoder(draft_model=draft, verifier=verifier, k=3)

    result = decoder.generate("prompt:", max_tokens=4)

    assert result.text == " The sky is blue"
    assert result.n_draft_tokens_accepted == 3
    assert result.n_draft_tokens_proposed == 3


def test_partial_acceptance():
    """Draft [' The', ' sky', ' was'] — mismatch at ' was' → 2 accepted + correction ' is'."""
    draft = MockDraftModel(_dtoks(" The", " sky", " was"))
    verifier = MockVerifier([_vtoks(" The", " sky", " is", " blue")])
    decoder = SpeculativeDecoder(draft_model=draft, verifier=verifier, k=3)

    result = decoder.generate("prompt:", max_tokens=3)

    assert result.text == " The sky is"
    assert result.n_draft_tokens_accepted == 2


def test_zero_acceptance():
    """Draft [' bad'] doesn't match verifier [' The'] → 0 accepted + correction ' The'."""
    draft = MockDraftModel(_dtoks(" bad"))
    verifier = MockVerifier([_vtoks(" The", " sky")])
    decoder = SpeculativeDecoder(draft_model=draft, verifier=verifier, k=1)

    result = decoder.generate("prompt:", max_tokens=1)

    assert result.text == " The"
    assert result.n_draft_tokens_accepted == 0


def test_plain_mode_no_draft_model():
    """draft_model=None → one Ollama token per step."""
    verifier = MockVerifier([
        _vtoks(" The"),
        _vtoks(" sky"),
        _vtoks(" is"),
    ])
    decoder = SpeculativeDecoder(draft_model=None, verifier=verifier, k=1)

    result = decoder.generate("prompt:", max_tokens=3)

    assert result.text == " The sky is"
    assert result.n_draft_tokens_accepted == 0  # no draft model


def test_empty_draft_falls_back_to_single_token():
    """Draft model returns [] → fallback to single Ollama token."""
    draft = MockDraftModel([])  # always empty
    verifier = MockVerifier([_vtoks(" hi"), _vtoks(" there"), _vtoks(" !")])
    decoder = SpeculativeDecoder(draft_model=draft, verifier=verifier, k=3)

    result = decoder.generate("prompt:", max_tokens=3)

    assert result.text == " hi there !"


# ── GenerationResult computed properties ─────────────────────────────────────

def test_tokens_per_second_nonzero():
    draft = MockDraftModel(_dtoks(" a", " b"))
    verifier = MockVerifier([_vtoks(" a", " b", " c")])
    decoder = SpeculativeDecoder(draft_model=draft, verifier=verifier, k=2)
    result = decoder.generate("x", max_tokens=3)
    assert result.tokens_per_second > 0


def test_acceptance_rate_is_fraction():
    draft = MockDraftModel(_dtoks(" a", " b", " c"))
    verifier = MockVerifier([_vtoks(" a", " b", " x", " y")])  # 2/3 match
    decoder = SpeculativeDecoder(draft_model=draft, verifier=verifier, k=3)
    result = decoder.generate("x", max_tokens=3)
    assert 0.0 <= result.acceptance_rate <= 1.0


def test_mean_accepted_length():
    draft = MockDraftModel(_dtoks(" a", " b", " c"))
    verifier = MockVerifier([_vtoks(" a", " b", " x", " y")])
    decoder = SpeculativeDecoder(draft_model=draft, verifier=verifier, k=3)
    result = decoder.generate("x", max_tokens=3)
    assert result.mean_accepted_length == pytest.approx(2.0)
