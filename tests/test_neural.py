"""
Unit tests use a lightweight mock model so no GPU/download is required.
Integration test (marked) loads TinyLlama for real.
"""
import pytest
import torch
from unittest.mock import MagicMock, patch
from olifant_speculative.draft_models.base import DraftModel, DraftToken


def _make_mock_model_and_tokenizer(vocab_size: int = 100):
    """Return a (mock_model, mock_tokenizer) pair wired for generate()."""
    tokenizer = MagicMock()
    tokenizer.return_value = {"input_ids": torch.tensor([[1, 2, 3]])}
    tokenizer.decode = lambda ids, **kw: " tok"

    # Simulate generate() returning 3 new tokens with scores
    new_ids = torch.tensor([[1, 2, 3, 10, 20, 30]])  # 3 prompt + 3 generated
    scores = tuple(
        torch.randn(1, vocab_size) for _ in range(3)
    )

    gen_output = MagicMock()
    gen_output.sequences = new_ids
    gen_output.scores = scores

    model = MagicMock()
    model.generate.return_value = gen_output
    return model, tokenizer


def test_neural_satisfies_protocol():
    from olifant_speculative.draft_models.neural import NeuralDraftModel
    with patch("olifant_speculative.draft_models.neural.AutoModelForCausalLM") as MockM, \
         patch("olifant_speculative.draft_models.neural.AutoTokenizer") as MockT:
        mock_model = MagicMock()
        mock_model.to.return_value = mock_model
        MockM.from_pretrained.return_value = mock_model
        MockT.from_pretrained.return_value = MagicMock()
        m = NeuralDraftModel(model_name="foo/bar-1B")
        assert isinstance(m, DraftModel)


def test_neural_name():
    from olifant_speculative.draft_models.neural import NeuralDraftModel
    with patch("olifant_speculative.draft_models.neural.AutoModelForCausalLM") as MockM, \
         patch("olifant_speculative.draft_models.neural.AutoTokenizer") as MockT:
        MockM.from_pretrained.return_value = MagicMock()
        MockT.from_pretrained.return_value = MagicMock()
        m = NeuralDraftModel(model_name="foo/bar-1B")
        assert "bar-1B" in m.name


def test_neural_draft_returns_k_tokens():
    from olifant_speculative.draft_models.neural import NeuralDraftModel

    mock_model, mock_tokenizer = _make_mock_model_and_tokenizer()
    mock_model.to.return_value = mock_model

    with patch("olifant_speculative.draft_models.neural.AutoModelForCausalLM") as MockM, \
         patch("olifant_speculative.draft_models.neural.AutoTokenizer") as MockT:
        MockM.from_pretrained.return_value = mock_model
        MockT.from_pretrained.return_value = mock_tokenizer

        drafter = NeuralDraftModel(model_name="foo/bar-1B")
        mock_tokenizer.return_value = {
            "input_ids": torch.tensor([[1, 2, 3]])
        }
        tokens = drafter.draft("hello world", n_tokens=3)

    assert len(tokens) == 3
    assert all(isinstance(t, DraftToken) for t in tokens)
    assert all(isinstance(t.logprob, float) for t in tokens)


@pytest.mark.integration
def test_live_tinyllama_drafts():
    from olifant_speculative.draft_models.neural import NeuralDraftModel
    model = NeuralDraftModel()  # downloads TinyLlama-1.1B
    tokens = model.draft("The sky is", n_tokens=3)
    assert len(tokens) == 3
