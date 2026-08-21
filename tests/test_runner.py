import csv
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

from olifant_speculative.benchmark.runner import BenchmarkRunner, BenchmarkResult
from olifant_speculative.benchmark.datasets import Prompt
from olifant_speculative.decoder import GenerationResult


def _mock_gen(text=" hello world", n_tokens=2, tps=10.0, mal=2.0, ar=0.67):
    g = MagicMock(spec=GenerationResult)
    g.text = text
    g.n_tokens_generated = n_tokens
    g.tokens_per_second = tps
    g.mean_accepted_length = mal
    g.acceptance_rate = ar
    g.n_draft_tokens_proposed = 3
    g.n_draft_tokens_accepted = 2
    g.wall_time_seconds = n_tokens / tps
    return g


def _mock_decoder(gen):
    d = MagicMock()
    d.generate.return_value = gen
    return d


def test_runner_produces_csv():
    prompts = [Prompt(id="p1", text="hello", task="general_text", reference=" world")]
    strategies = {"ngram": _mock_decoder(_mock_gen())}

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = str(Path(tmpdir) / "results.csv")
        runner = BenchmarkRunner(
            strategies=strategies,
            k_values=[3],
            output_path=out_path,
        )
        results = runner.run(prompts, max_tokens=5)

    assert len(results) == 1
    r = results[0]
    assert r.strategy == "ngram"
    assert r.k == 3
    assert r.prompt_id == "p1"
    assert r.task == "general_text"
    assert isinstance(r.rouge_l, float)


def test_runner_writes_valid_csv():
    prompts = [
        Prompt(id="p1", text="hello", task="general_text", reference=" world"),
        Prompt(id="p2", text="def f():", task="code",
               test_code="assert f() is None\ncheck(f)"),
    ]
    strategies = {
        "ngram": _mock_decoder(_mock_gen(text="def f():\n    pass")),
        "olifant": _mock_decoder(_mock_gen()),
    }

    with tempfile.TemporaryDirectory() as tmpdir:
        out_path = str(Path(tmpdir) / "results.csv")
        runner = BenchmarkRunner(
            strategies=strategies, k_values=[3, 5], output_path=out_path
        )
        runner.run(prompts, max_tokens=5)

        with open(out_path) as f:
            reader = csv.DictReader(f)
            rows = list(reader)

    # 2 strategies × 2 k_values × 2 prompts = 8 rows
    assert len(rows) == 8
    assert set(rows[0].keys()) >= {
        "strategy", "task", "k", "prompt_id",
        "tokens_per_second", "mean_accepted_length",
        "acceptance_rate", "rouge_l", "pass_at_1",
    }


def test_runner_sets_decoder_k():
    prompts = [Prompt(id="p1", text="hello", task="general_text")]
    decoder = _mock_decoder(_mock_gen())
    runner = BenchmarkRunner(
        strategies={"x": decoder}, k_values=[7], output_path="/dev/null"
    )
    runner.run(prompts, max_tokens=5)
    assert decoder.k == 7


def test_steps_sidecar_written(tmp_path):
    """Runner writes a JSONL steps trace when steps_path is set."""
    import json
    from olifant_speculative.benchmark.runner import BenchmarkRunner
    from olifant_speculative.decoder import GenerationResult
    from olifant_speculative.benchmark.datasets import Prompt

    class FakeDecoder:
        k = 5
        draft_model = object()
        def generate(self, prompt, max_tokens):
            return GenerationResult(
                text="x", n_steps=2, n_tokens_generated=4,
                n_draft_tokens_proposed=6, n_draft_tokens_accepted=2,
                wall_time_seconds=0.1, steps=[(0, 3, 1), (2, 3, 1)],
            )

    out = tmp_path / "r.csv"
    side = tmp_path / "steps.jsonl"
    runner = BenchmarkRunner(
        strategies={"fake": FakeDecoder()}, k_values=[5],
        output_path=str(out), steps_path=str(side),
    )
    prompts = [Prompt(id="p0", task="legal", text="hello world")]
    runner.run(prompts, max_tokens=4)
    lines = [json.loads(l) for l in side.read_text().splitlines()]
    assert len(lines) == 1
    assert lines[0]["strategy"] == "fake" and lines[0]["steps"] == [[0, 3, 1], [2, 3, 1]]
