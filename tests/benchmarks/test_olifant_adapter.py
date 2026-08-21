"""Unit tests for OlifantAdapter using a mock OlifantAttention."""
import math
import unittest.mock as mock

from benchmarks.adapters.olifant_adapter import OlifantAdapter
from benchmarks.evaluator import EvalResult, Evaluator


def _make_mock_model(vocab, dist=None):
    """Return a mock OlifantAttention with controllable next_token_dist output."""
    if dist is None:
        dist = {vocab[0]: 1.0}
    m = mock.MagicMock()
    m.vocab = vocab  # public property
    m.next_token_dist.return_value = dist
    m.reset_memories.return_value = None
    m.update_memories.return_value = None
    return m


def test_olifant_adapter_satisfies_protocol():
    vocab = ["a", "b"]
    adapter = OlifantAdapter(_make_mock_model(vocab))
    assert isinstance(adapter, Evaluator)


def test_evaluate_perfect_accuracy():
    """When the model always predicts the correct next token, accuracy should be 1.0."""
    vocab = ["a", "b", "c"]
    sentences = [["a", "b", "c"]]
    model = _make_mock_model(vocab)

    def smart_predict(context):
        mapping = {("a",): {"b": 1.0}, ("a", "b"): {"c": 1.0}}
        key = tuple(context[-4:])
        return mapping.get(key, {"a": 1.0})

    model.next_token_dist.side_effect = smart_predict
    adapter = OlifantAdapter(model)
    result = adapter.evaluate(sentences)
    assert result.accuracy == 1.0


def test_evaluate_oov_tokens_excluded():
    """OOV tokens (not in vocab) should not count toward accuracy or perplexity."""
    vocab = ["a", "b"]
    sentences = [["a", "b", "UNKNOWN_TOKEN"]]
    model = _make_mock_model(vocab, dist={"a": 0.5, "b": 0.5})
    adapter = OlifantAdapter(model)
    result = adapter.evaluate(sentences)
    # UNKNOWN_TOKEN is OOV; oov_rate should be 1/3
    assert abs(result.oov_rate - 1 / 3) < 1e-6


def test_evaluate_returns_eval_result():
    vocab = ["a", "b"]
    sentences = [["a", "b"]]
    adapter = OlifantAdapter(_make_mock_model(vocab))
    result = adapter.evaluate(sentences)
    assert isinstance(result, EvalResult)
    assert result.name == "OlifantAttention"
    assert result.perplexity > 0
    assert result.oov_rate == 0.0


def test_reset_called_per_sentence():
    """reset_memories() must be called once per sentence, not per token."""
    vocab = ["a", "b", "c"]
    sentences = [["a", "b"], ["b", "c"]]
    model = _make_mock_model(vocab)
    adapter = OlifantAdapter(model)
    adapter.evaluate(sentences)
    assert model.reset_memories.call_count == 2
