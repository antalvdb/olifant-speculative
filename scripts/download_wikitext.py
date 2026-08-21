#!/usr/bin/env python3
"""
Download WikiText-103 train split and write it as a plain-text corpus.

The output file is suitable as input to train_olifant.py --corpus.

Usage:
    python scripts/download_wikitext.py
    python scripts/download_wikitext.py --output data/wikitext103_train.txt
    python scripts/download_wikitext.py --split test   # for inspection
"""
import argparse
import logging
import sys
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download WikiText-103 and write as plain-text corpus"
    )
    parser.add_argument(
        "--output", default="data/wikitext103_train.txt",
        help="Output file path (default: data/wikitext103_train.txt)"
    )
    parser.add_argument(
        "--split", default="train", choices=["train", "validation", "test"],
        help="Dataset split to download (default: train)"
    )
    args = parser.parse_args()

    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("'datasets' package required: pip install datasets")
        sys.exit(1)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Downloading WikiText-103 (%s split) …", args.split)
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split=args.split)

    n_text, n_blank = 0, 0
    with out_path.open("w", encoding="utf-8") as fout:
        for row in ds:
            text = row["text"]
            if not text.strip() or text.strip().startswith("="):
                fout.write("\n")
                n_blank += 1
            else:
                fout.write(text.strip() + "\n")
                n_text += 1

    logger.info("Done: %d text lines, %d blank lines → %s", n_text, n_blank, out_path)
    logger.info("File size: %.1f MB", out_path.stat().st_size / 1e6)
    logger.info("")
    logger.info("To train an Olifant model on this corpus:")
    logger.info("  python scripts/train_olifant.py --corpus %s --output models/olifant-wikitext --algorithm a1", out_path)


if __name__ == "__main__":
    main()
