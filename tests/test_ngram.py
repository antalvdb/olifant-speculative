import pytest
from olifant_speculative.draft_models.ngram import NgramDraftModel
from olifant_speculative.draft_models.base import DraftModel, DraftToken


PROMPT = "the cat sat on the mat the cat sat on the"


def test_ngram_satisfies_protocol():
    assert isinstance(NgramDraftModel(), DraftModel)


def test_ngram_name():
    assert NgramDraftModel(n=4).name == "ngram-4"


def test_drafts_exactly_k_tokens_when_context_is_rich():
    model = NgramDraftModel(n=3)
    tokens = model.draft(PROMPT, n_tokens=3)
    assert len(tokens) == 3
    assert all(isinstance(t, DraftToken) for t in tokens)


def test_drafts_fewer_tokens_on_unseen_context():
    model = NgramDraftModel(n=3)
    tokens = model.draft("xyz abc", n_tokens=5)
    # Minimal context → no match → empty list
    assert isinstance(tokens, list)
    assert len(tokens) == 0


def test_draft_tokens_are_strings():
    model = NgramDraftModel(n=3)
    tokens = model.draft(PROMPT, n_tokens=2)
    assert all(isinstance(t.text, str) and len(t.text) > 0 for t in tokens)


def test_greedy_most_frequent_continuation():
    # "the cat" → "sat" appears twice, "mat" once: should draft "sat"
    model = NgramDraftModel(n=2)
    tokens = model.draft("the cat sat on the mat the cat", n_tokens=1)
    assert tokens[0].text.strip() == "sat"
