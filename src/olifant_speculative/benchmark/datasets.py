from __future__ import annotations

from dataclasses import dataclass, field

from datasets import load_dataset


@dataclass
class Prompt:
    id: str
    text: str
    task: str            # "general_text" or "code"
    reference: str | None = None   # filled by BenchmarkRunner (plain Ollama output)
    test_code: str | None = None   # HumanEval test harness


def load_general_text_prompts(
    n: int = 100,
    prefix_words: int = 50,
) -> list[Prompt]:
    """Load up to *n* prompts from WikiText-103 test split.

    Each prompt is the first *prefix_words* words of a long passage.
    Passages with fewer than prefix_words + 10 words are skipped.
    """
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="test")
    prompts: list[Prompt] = []
    for i, row in enumerate(ds):
        text = row["text"].strip()
        words = text.split()
        if len(words) < prefix_words + 10:
            continue
        prompts.append(
            Prompt(
                id=f"wikitext-{i}",
                text=" ".join(words[:prefix_words]),
                task="general_text",
            )
        )
        if len(prompts) >= n:
            break
    return prompts


def load_code_prompts() -> list[Prompt]:
    """Load all 164 HumanEval problems from HuggingFace Hub."""
    ds = load_dataset("openai_humaneval", split="test")
    prompts: list[Prompt] = []
    for row in ds:
        test_harness = row["test"] + f"\ncheck({row['entry_point']})"
        prompts.append(
            Prompt(
                id=row["task_id"],
                text=row["prompt"],
                task="code",
                test_code=test_harness,
            )
        )
    return prompts


def load_medical_prompts(
    n: int = 100,
    prefix_words: int = 50,
) -> list[Prompt]:
    """Load up to *n* prompts from PubMed article abstracts (ccdv/pubmed-summarization).

    Each prompt is the first *prefix_words* words of a PubMed article.
    Articles shorter than prefix_words + 10 words are skipped.
    """
    ds = load_dataset("ccdv/pubmed-summarization", split="test", streaming=True)
    prompts: list[Prompt] = []
    for i, row in enumerate(ds):
        text = row["article"].strip()
        words = text.split()
        if len(words) < prefix_words + 10:
            continue
        prompts.append(
            Prompt(
                id=f"pubmed-{i}",
                text=" ".join(words[:prefix_words]),
                task="medical",
            )
        )
        if len(prompts) >= n:
            break
    return prompts


def load_legal_prompts(
    n: int = 100,
    prefix_words: int = 50,
) -> list[Prompt]:
    """Load up to *n* prompts from EU legislative texts (coastalcph/lex_glue eurlex).

    Each prompt is the first *prefix_words* words of an EU legal document.
    Documents shorter than prefix_words + 10 words are skipped.
    """
    ds = load_dataset("coastalcph/lex_glue", "eurlex", split="test", streaming=True)
    prompts: list[Prompt] = []
    for i, row in enumerate(ds):
        text = row["text"].strip()
        words = text.split()
        if len(words) < prefix_words + 10:
            continue
        prompts.append(
            Prompt(
                id=f"eurlex-{i}",
                text=" ".join(words[:prefix_words]),
                task="legal",
            )
        )
        if len(prompts) >= n:
            break
    return prompts
