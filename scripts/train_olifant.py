#!/usr/bin/env python3
"""
Train an Olifant (TiMBL memory-based LM) model with the Mistral tokenizer.

Pipeline:
  1. Tokenize raw text with the Mistral tokenizer  → <corpus>_tok.txt
  2. Apply continuous windowing                     → <corpus>_tok.l4r0
  3. Train TiMBL                                   → <output_dir>/<name>.ibase

Usage examples:
  # Train on a single file, save model to models/olifant-mistral/
  python scripts/train_olifant.py --corpus data/train.txt --output models/olifant-mistral

  # Download WikiText-103 automatically and train on it
  python scripts/train_olifant.py --wikitext --output models/olifant-wikitext --algorithm a1

  # Use a different window size or compression
  python scripts/train_olifant.py --corpus data/train.txt --output models/olifant-mistral \\
      --window 6 --algorithm a1

  # Use a local Mistral tokenizer
  python scripts/train_olifant.py --corpus data/train.txt --output models/olifant-mistral \\
      --tokenizer /path/to/mistral-tokenizer
"""
from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
from pathlib import Path

from transformers import AutoTokenizer

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# ── WikiText-103 download ─────────────────────────────────────────────────────

def download_wikitext(output_dir: Path, split: str = "train") -> Path:
    """Download a WikiText-103 split and write it as a plain-text corpus.

    Paragraphs are separated by blank lines (block boundaries for windowing).
    Section headings (lines starting with ' =') are skipped.
    Returns the path to the written corpus file.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("'datasets' package required: pip install datasets")
        sys.exit(1)

    out_path = output_dir / f"wikitext103_{split}.txt"
    if out_path.exists():
        logger.info("WikiText-103 corpus already exists at %s, skipping download.", out_path)
        return out_path

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading WikiText-103 %s split via HuggingFace datasets …", split)
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split=split)

    n_lines = 0
    with out_path.open("w", encoding="utf-8") as fout:
        for row in ds:
            text = row["text"]
            # Skip empty lines and section headings
            if not text.strip() or text.strip().startswith("="):
                fout.write("\n")
            else:
                fout.write(text.strip() + "\n")
                n_lines += 1

    logger.info("WikiText-103 %s corpus written: %d text lines → %s", split, n_lines, out_path)
    return out_path


# ── PubMed download ───────────────────────────────────────────────────────────

def download_pubmed(output_dir: Path, split: str = "train") -> Path:
    """Download PubMed articles (ccdv/pubmed-summarization) as a plain-text corpus.

    Each article becomes one line; articles are separated by blank lines.
    Returns the path to the written corpus file.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("'datasets' package required: pip install datasets")
        sys.exit(1)

    out_path = output_dir / f"pubmed_{split}.txt"
    if out_path.exists():
        logger.info("PubMed corpus already exists at %s, skipping download.", out_path)
        return out_path

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading PubMed summarization %s split …", split)
    ds = load_dataset("ccdv/pubmed-summarization", split=split, streaming=True)

    n_lines = 0
    with out_path.open("w", encoding="utf-8") as fout:
        for row in ds:
            text = row["article"].strip()
            if not text:
                continue
            fout.write(text + "\n\n")
            n_lines += 1

    logger.info("PubMed %s corpus written: %d articles → %s", split, n_lines, out_path)
    return out_path


# ── EurLex download ───────────────────────────────────────────────────────────

def download_eurlex(output_dir: Path, split: str = "train") -> Path:
    """Download EU legislative texts (coastalcph/lex_glue eurlex) as a plain-text corpus.

    Each document becomes a block separated by blank lines.
    Returns the path to the written corpus file.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("'datasets' package required: pip install datasets")
        sys.exit(1)

    out_path = output_dir / f"eurlex_{split}.txt"
    if out_path.exists():
        logger.info("EurLex corpus already exists at %s, skipping download.", out_path)
        return out_path

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading EurLex (lex_glue eurlex) %s split …", split)
    ds = load_dataset("coastalcph/lex_glue", "eurlex", split=split, streaming=True)

    n_lines = 0
    with out_path.open("w", encoding="utf-8") as fout:
        for row in ds:
            text = row["text"].strip()
            if not text:
                continue
            fout.write(text + "\n\n")
            n_lines += 1

    logger.info("EurLex %s corpus written: %d documents → %s", split, n_lines, out_path)
    return out_path


def download_fineweb(output_dir: Path, max_docs: int = 1_200_000) -> Path:
    """Download FineWeb-Edu (sample-10BT) as a plain-text corpus.

    Streams the first max_docs documents to match the scale of the original
    training (~268M instances from one data shard).
    Returns the path to the written corpus file.
    """
    try:
        from datasets import load_dataset
        from itertools import islice
    except ImportError:
        logger.error("'datasets' package required: pip install datasets")
        sys.exit(1)

    out_path = output_dir / "fineweb_edu_sample.txt"
    if out_path.exists():
        logger.info("FineWeb-Edu corpus already exists at %s, skipping download.", out_path)
        return out_path

    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading FineWeb-Edu sample-10BT (up to %d documents) …", max_docs)
    ds = load_dataset(
        "HuggingFaceFW/fineweb-edu",
        "sample-10BT",
        split="train",
        streaming=True,
    )

    n_lines = 0
    with out_path.open("w", encoding="utf-8") as fout:
        for row in islice(ds, max_docs):
            text = row["text"].strip()
            if not text:
                continue
            fout.write(text + "\n\n")
            n_lines += 1

    logger.info("FineWeb-Edu corpus written: %d documents → %s", n_lines, out_path)
    return out_path


# ── Step 1: Tokenize ──────────────────────────────────────────────────────────

def tokenize(corpus_path: Path, tokenizer_name: str) -> Path:
    """Tokenize raw text using the Mistral tokenizer.

    Each line of the corpus is tokenized independently (blank lines reset
    the context window in the next step). Outputs a file where each line
    contains space-separated token strings, e.g.:
        ▁The ▁quick ▁brown ▁fox
    """
    logger.info("Loading tokenizer: %s", tokenizer_name)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    out_path = corpus_path.with_suffix(".tok.txt")
    logger.info("Tokenizing %s → %s", corpus_path, out_path)

    with corpus_path.open(encoding="utf-8") as fin, \
         out_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            stripped = line.rstrip("\n")
            if not stripped:
                fout.write("\n")  # preserve blank lines as block boundaries
                continue
            tokens = tokenizer.tokenize(stripped)
            fout.write(" ".join(tokens) + "\n")

    logger.info("Tokenization done: %d lines written", sum(1 for _ in out_path.open()))
    return out_path


# ── Step 2: Continuous windowing ──────────────────────────────────────────────

def window(tok_path: Path, window_size: int) -> Path:
    """Create TiMBL-format 'context target' instances.

    Uses blank lines as block boundaries (same behaviour as the olifant
    olifant-continuous-windowing script). Each block is padded with
    window_size underscores at the start so the first real token also
    gets a full context.

    Output format (one instance per line):
        <tok1> <tok2> ... <tokN> <target>
    """
    out_path = tok_path.with_suffix(f".l{window_size}r0")
    logger.info("Windowing (size=%d) %s → %s", window_size, tok_path, out_path)

    n_instances = 0
    with tok_path.open(encoding="utf-8") as fin, \
         out_path.open("w", encoding="utf-8") as fout:

        block: list[str] = []

        def flush_block():
            nonlocal n_instances
            if not block:
                return
            padded = ["_"] * window_size + block
            for i in range(window_size, len(padded) - 1):
                context = padded[i - window_size : i]
                target = padded[i]
                fout.write(" ".join(context) + " " + target + "\n")
                n_instances += 1
            block.clear()

        for line in fin:
            stripped = line.strip()
            if not stripped:
                flush_block()
            else:
                block.extend(stripped.split())

        flush_block()  # handle final block if file doesn't end with blank line

    logger.info("Windowing done: %d instances", n_instances)
    return out_path


# ── Step 3: Train TiMBL ───────────────────────────────────────────────────────

def train_timbl(instances_path: Path, output_dir: Path, algorithm: str, distribution: bool = False) -> Path:
    """Run TiMBL to build the indexed instance base (.ibase).

    algorithm:
      a0 — IB1, pure k-NN   (no compression, largest file, exact k-NN)
      a1 — IGTree            (~90-95% compression, much faster inference, lossy)
      a4 — TRIBL2            (hybrid IB1/IGTree, partial compression)

    distribution:
      True  — store full class distribution at each IGTree node (+D flag).
               Required if you want per-class probabilities at query time.
               Produces larger ibases and slower queries.
      False — store only the majority class (top-1). Smaller ibases,
               faster queries. Sufficient for speculative decoding.
    """
    timbl_bin = shutil.which("timbl")
    if timbl_bin is None:
        logger.error("timbl not found on PATH. Install with: brew install timbl")
        sys.exit(1)

    output_dir.mkdir(parents=True, exist_ok=True)
    ibase_path = output_dir / (instances_path.stem + ".ibase")

    cmd = [
        timbl_bin,
        "-f", str(instances_path),
        f"-{algorithm}",
        "-I", str(ibase_path),
    ]
    if distribution:
        cmd.append("+D")
    logger.info("Training TiMBL: %s", " ".join(cmd))
    logger.info("This may take several minutes for large corpora …")

    result = subprocess.run(cmd)
    if result.returncode != 0 and not ibase_path.exists():
        logger.error("TiMBL training failed (rc=%d) and no ibase was written.", result.returncode)
        sys.exit(1)
    if result.returncode != 0:
        logger.warning("TiMBL exited with rc=%d but ibase exists — continuing.", result.returncode)

    logger.info("TiMBL training done: %s", ibase_path)
    return ibase_path


# ── Step 4: Write model config ────────────────────────────────────────────────

def write_config(output_dir: Path, ibase_path: Path, tokenizer_name: str, window_size: int, algorithm: str, distribution: bool = False) -> None:
    """Write a simple JSON config so OlifantDraftModel can find all the pieces."""
    import json
    config = {
        "ibase": ibase_path.name,
        "tokenizer": tokenizer_name,
        "window_size": window_size,
        "algorithm": algorithm,
        "distribution": distribution,
    }
    config_path = output_dir / "olifant_config.json"
    config_path.write_text(json.dumps(config, indent=2))
    logger.info("Config written to %s", config_path)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train an Olifant TiMBL model with the Mistral tokenizer"
    )
    corpus_group = parser.add_mutually_exclusive_group(required=True)
    corpus_group.add_argument(
        "--corpus",
        help="Path to raw text training corpus (UTF-8, one paragraph per line, "
             "blank lines as block boundaries)"
    )
    corpus_group.add_argument(
        "--wikitext", action="store_true",
        help="Download WikiText-103 train split automatically and use it as the corpus"
    )
    corpus_group.add_argument(
        "--wikitext-test", action="store_true",
        help="Download WikiText-103 test split (memorisation upper-bound experiment)"
    )
    corpus_group.add_argument(
        "--pubmed", action="store_true",
        help="Download PubMed train split (ccdv/pubmed-summarization) as the corpus"
    )
    corpus_group.add_argument(
        "--eurlex", action="store_true",
        help="Download EurLex train split (coastalcph/lex_glue eurlex) as the corpus"
    )
    corpus_group.add_argument(
        "--fineweb", action="store_true",
        help="Download FineWeb-Edu shard train_000001 (HuggingFaceFW/fineweb-edu) as the corpus"
    )
    parser.add_argument(
        "--output", required=True,
        help="Directory where the trained model (.ibase + config) will be saved"
    )
    parser.add_argument(
        "--tokenizer", default="mistralai/Mistral-7B-v0.1",
        help="HuggingFace repo ID or local path for the tokenizer "
             "(default: mistralai/Mistral-7B-v0.1)"
    )
    parser.add_argument(
        "--window", type=int, default=4,
        help="Context window size in tokens (default: 4, i.e. l4r0)"
    )
    parser.add_argument(
        "--algorithm", choices=["a0", "a1", "a4"], default="a0",
        help="TiMBL algorithm: a0=IB1 pure k-NN (default), a1=IGTree (lossy, fastest), a4=TRIBL2 (hybrid)"
    )
    parser.add_argument(
        "--keep-intermediates", action="store_true",
        help="Keep the tokenized and windowed files after training"
    )
    parser.add_argument(
        "--distribution", action="store_true", default=False,
        help="Store full class distributions at each IGTree node (+D flag). "
             "Makes the ibase larger and queries slower. Not needed for "
             "speculative decoding, which only uses the top-1 prediction."
    )
    args = parser.parse_args()

    output_dir = Path(args.output).resolve()

    if args.wikitext:
        corpus_path = download_wikitext(output_dir, split="train")
    elif args.wikitext_test:
        corpus_path = download_wikitext(output_dir, split="test")
    elif args.pubmed:
        corpus_path = download_pubmed(output_dir, split="train")
    elif args.eurlex:
        corpus_path = download_eurlex(output_dir, split="train")
    elif args.fineweb:
        corpus_path = download_fineweb(output_dir)
    else:
        corpus_path = Path(args.corpus).resolve()
        if not corpus_path.exists():
            logger.error("Corpus file not found: %s", corpus_path)
            sys.exit(1)

    # Run pipeline
    tok_path       = tokenize(corpus_path, args.tokenizer)
    instances_path = window(tok_path, args.window)
    ibase_path     = train_timbl(instances_path, output_dir, args.algorithm, distribution=args.distribution)
    write_config(output_dir, ibase_path, args.tokenizer, args.window, args.algorithm, distribution=args.distribution)

    if not args.keep_intermediates:
        tok_path.unlink(missing_ok=True)
        instances_path.unlink(missing_ok=True)
        logger.info("Intermediate files removed (use --keep-intermediates to retain them)")

    logger.info("Done. Model saved to: %s", output_dir)
    logger.info("")
    logger.info("To use in the benchmark:")
    logger.info("  python benchmarks/run_benchmark.py --olifant-model %s --olifant-tokenizer %s",
                output_dir, args.tokenizer)


if __name__ == "__main__":
    main()
