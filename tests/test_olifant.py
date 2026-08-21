import torch
import pytest
from unittest.mock import MagicMock, patch
from olifant_speculative.draft_models.base import DraftModel, DraftToken


def _make_mock_olifant(n_prompt: int = 3, n_new: int = 3, vocab: int = 100):
    tokenizer = MagicMock()
    tokenizer.return_value = {"input_ids": torch.tensor([list(range(n_prompt))])}
    tokenizer.decode = lambda ids, **kw: " tok"

    new_ids = torch.tensor([list(range(n_prompt + n_new))])
    scores = tuple(torch.randn(1, vocab) for _ in range(n_new))

    gen_out = MagicMock()
    gen_out.sequences = new_ids
    gen_out.scores = scores

    model = MagicMock()
    model.generate.return_value = gen_out
    return model, tokenizer


def test_olifant_name():
    from olifant_speculative.draft_models.olifant import OlifantDraftModel
    with patch("olifant_speculative.draft_models.olifant.AutoModelForCausalLM") as MockM, \
         patch("olifant_speculative.draft_models.olifant.AutoTokenizer") as MockT:
        MockM.from_pretrained.return_value = MagicMock()
        MockT.from_pretrained.return_value = MagicMock()
        assert OlifantDraftModel().name == "olifant"


def test_olifant_drafts_k_tokens():
    from olifant_speculative.draft_models.olifant import OlifantDraftModel

    mock_model, mock_tokenizer = _make_mock_olifant(n_new=4)

    with patch("olifant_speculative.draft_models.olifant.AutoModelForCausalLM") as MockM, \
         patch("olifant_speculative.draft_models.olifant.AutoTokenizer") as MockT:
        MockM.from_pretrained.return_value = mock_model
        MockT.from_pretrained.return_value = mock_tokenizer

        drafter = OlifantDraftModel()
        mock_tokenizer.return_value = {"input_ids": torch.tensor([[1, 2, 3]])}
        tokens = drafter.draft("hello world", n_tokens=4)

    assert len(tokens) == 4
    assert all(isinstance(t, DraftToken) for t in tokens)


def test_olifant_falls_back_when_scores_unavailable():
    """Olifant may not support output_scores; model must not raise."""
    from olifant_speculative.draft_models.olifant import OlifantDraftModel

    tokenizer = MagicMock()
    tokenizer.return_value = {"input_ids": torch.tensor([[1, 2, 3]])}
    tokenizer.decode = lambda ids, **kw: " tok"

    # Simulate model that raises on output_scores=True
    def fake_generate(**kwargs):
        if kwargs.get("output_scores"):
            raise TypeError("unsupported argument output_scores")
        out = MagicMock()
        out.sequences = torch.tensor([[1, 2, 3, 10, 20]])
        out.scores = None
        return out

    mock_model = MagicMock()
    mock_model.generate.side_effect = fake_generate

    with patch("olifant_speculative.draft_models.olifant.AutoModelForCausalLM") as MockM, \
         patch("olifant_speculative.draft_models.olifant.AutoTokenizer") as MockT:
        MockM.from_pretrained.return_value = mock_model
        MockT.from_pretrained.return_value = tokenizer

        drafter = OlifantDraftModel()
        tokenizer.return_value = {"input_ids": torch.tensor([[1, 2, 3]])}
        tokens = drafter.draft("hello", n_tokens=2)

    assert len(tokens) == 2
    assert all(t.logprob == 0.0 for t in tokens)  # no scores → 0.0 placeholder


@pytest.mark.integration
def test_live_olifant_drafts():
    from olifant_speculative.draft_models.olifant import OlifantDraftModel
    model = OlifantDraftModel()  # downloads antalvdb/olifant-hf
    tokens = model.draft("The sky is", n_tokens=3)
    assert len(tokens) <= 3  # may produce fewer tokens
