"""Tests for the Evaluator protocol and EvalResult dataclass."""
from benchmarks.evaluator import EvalResult, Evaluator


def test_eval_result_fields():
    r = EvalResult(perplexity=10.5, accuracy=0.42, oov_rate=0.03, name="test")
    assert r.perplexity == 10.5
    assert r.accuracy == 0.42
    assert r.oov_rate == 0.03
    assert r.name == "test"


def test_eval_result_accuracy_optional():
    r = EvalResult(perplexity=10.5, accuracy=None, oov_rate=0.0, name="test")
    assert r.accuracy is None


def test_evaluator_protocol_is_runtime_checkable():
    """Any object with .name and .evaluate() satisfies the Evaluator protocol."""

    class FakeEvaluator:
        name = "fake"

        def evaluate(self, sentences):
            return EvalResult(perplexity=1.0, accuracy=1.0, oov_rate=0.0, name=self.name)

    assert isinstance(FakeEvaluator(), Evaluator)


def test_evaluator_protocol_rejects_missing_method():
    class Incomplete:
        name = "bad"
        # missing evaluate()

    assert not isinstance(Incomplete(), Evaluator)
