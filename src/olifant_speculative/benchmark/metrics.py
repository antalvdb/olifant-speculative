from __future__ import annotations

import os
import subprocess
import sys
import tempfile

from rouge_score import rouge_scorer


def compute_rouge_l(hypothesis: str, reference: str) -> float:
    """Return ROUGE-L F1 score between hypothesis and reference strings."""
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=False)
    return scorer.score(reference, hypothesis)["rougeL"].fmeasure


def evaluate_code(
    completion: str,
    test_code: str,
    timeout: float = 10.0,
) -> bool:
    """Return True if completion + test_code executes without error.

    Runs in a subprocess with a hard timeout. Syntax errors, assertion
    failures, and timeouts all return False.
    """
    full_source = completion + "\n\n" + test_code
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".py",
        delete=False,
        encoding="utf-8",
    ) as fh:
        fh.write(full_source)
        tmp_path = fh.name

    try:
        result = subprocess.run(
            [sys.executable, tmp_path],
            timeout=timeout,
            capture_output=True,
        )
        return result.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    finally:
        os.unlink(tmp_path)
