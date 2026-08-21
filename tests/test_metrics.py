import os
import sys
import pytest
import tempfile
from olifant_speculative.benchmark.metrics import compute_rouge_l, evaluate_code


def test_rouge_l_perfect_match():
    assert compute_rouge_l("the cat sat", "the cat sat") == pytest.approx(1.0)


def test_rouge_l_no_overlap():
    score = compute_rouge_l("hello world", "foo bar baz")
    assert score == pytest.approx(0.0)


def test_rouge_l_partial_overlap():
    score = compute_rouge_l("the cat sat on the mat", "the cat sat")
    assert 0.0 < score < 1.0


def test_evaluate_code_passing():
    code = "def add(a, b):\n    return a + b\n"
    test = "assert add(1, 2) == 3\nassert add(0, 0) == 0\n"
    assert evaluate_code(code, test) is True


def test_evaluate_code_failing():
    code = "def add(a, b):\n    return a - b\n"
    test = "assert add(1, 2) == 3\n"
    assert evaluate_code(code, test) is False


def test_evaluate_code_timeout():
    code = "def add(a, b):\n    while True: pass\n    return a + b\n"
    test = "assert add(1, 2) == 3\n"
    assert evaluate_code(code, test, timeout=1.0) is False


def test_evaluate_code_syntax_error():
    code = "def add(a b):\n    return a + b\n"
    test = "assert add(1, 2) == 3\n"
    assert evaluate_code(code, test) is False
