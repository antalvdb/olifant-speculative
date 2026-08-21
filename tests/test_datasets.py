from unittest.mock import patch, MagicMock
from olifant_speculative.benchmark.datasets import (
    Prompt,
    load_general_text_prompts,
    load_code_prompts,
)


def _make_wikitext_rows():
    return [
        {"text": " ".join(f"word{i}" for i in range(100))},  # long enough
        {"text": "short"},                                    # too short — skip
        {"text": " ".join(f"word{i}" for i in range(80))},
    ]


def _make_humaneval_rows():
    return [
        {
            "task_id": "HumanEval/0",
            "prompt": "def add(a, b):\n    ",
            "test": "assert add(1,2)==3",
            "entry_point": "add",
        },
        {
            "task_id": "HumanEval/1",
            "prompt": "def sub(a, b):\n    ",
            "test": "assert sub(3,1)==2",
            "entry_point": "sub",
        },
    ]


def test_prompt_dataclass_fields():
    p = Prompt(id="x", text="hello", task="general_text")
    assert p.reference is None
    assert p.test_code is None


def test_load_general_text_prompts_filters_short():
    with patch("olifant_speculative.benchmark.datasets.load_dataset") as mock_ds:
        mock_ds.return_value = _make_wikitext_rows()
        prompts = load_general_text_prompts(n=10, prefix_words=50)
    # "short" row should be filtered out
    assert len(prompts) == 2
    assert all(p.task == "general_text" for p in prompts)
    assert all(len(p.text.split()) == 50 for p in prompts)


def test_load_general_text_prompts_respects_n():
    rows = [{"text": " ".join(f"w{i}" for i in range(100))} for _ in range(20)]
    with patch("olifant_speculative.benchmark.datasets.load_dataset") as mock_ds:
        mock_ds.return_value = rows
        prompts = load_general_text_prompts(n=5, prefix_words=50)
    assert len(prompts) == 5


def test_load_code_prompts():
    with patch("olifant_speculative.benchmark.datasets.load_dataset") as mock_ds:
        mock_ds.return_value = _make_humaneval_rows()
        prompts = load_code_prompts()
    assert len(prompts) == 2
    assert prompts[0].id == "HumanEval/0"
    assert prompts[0].task == "code"
    assert "check(add)" in prompts[0].test_code
