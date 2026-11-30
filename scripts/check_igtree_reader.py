"""Check the GGUF reader against TiMBL on a large set of context windows.

For every window, `timbl -t` on the original .ibase and native/igtree_predict
on the converted .gguf must give the same predicted token and the same match
depth. For models with counts, the count of the predicted token and the total
are compared on a sample of the windows.

Windows come from the given text files (tokenized per line, padded with "_" at
the start of a line, as in training) and from random token IDs, which exercise
the paths where little or nothing matches.

Usage:
    python scripts/check_igtree_reader.py models/olifant-eurlex models/gguf/olifant-eurlex.gguf \
        --texts models/olifant-eurlex/eurlex_train.txt models/olifant-pubmed/pubmed_train.txt \
        --windows 1000000 --workdir /tmp/igtree-check
"""
from __future__ import annotations

import argparse
import json
import random
import re
import subprocess
import sys
import time
from pathlib import Path

PAIR_RE = re.compile(r"(\S+) ([0-9.e+]+)(?:, |$)")


def make_windows(texts: list[Path], tokenizer, window: int, n_text: int, n_random: int, seed: int):
    per_file = n_text // max(len(texts), 1)
    out: list[list[str]] = []
    for path in texts:
        got = 0
        with path.open(encoding="utf-8") as f:
            for line in f:
                toks = tokenizer.tokenize(line.strip())
                if not toks:
                    continue
                padded = ["_"] * window + toks
                for i in range(window, len(padded)):
                    out.append(padded[i - window:i])
                got += len(toks)
                if got >= per_file:
                    break
    rng = random.Random(seed)
    # TiMBL's file format cannot hold a token with whitespace or a control
    # character in it (the vocabulary has a few, such as a carriage return).
    vocab = [t for t in tokenizer.convert_ids_to_tokens(list(range(3, tokenizer.vocab_size)))
             if t.split() == [t] and t.isprintable()]
    seen = out[:]                       # mix real and random context positions
    for _ in range(n_random):
        w = list(rng.choice(seen)) if seen else ["_"] * window
        for j in rng.sample(range(window), rng.randint(1, window)):
            w[j] = rng.choice(vocab)
        out.append(w)
    return out


def parse_timbl_line(line: str, window: int, with_counts: bool):
    parts = line.rstrip("\n").split(" ", window)
    rest = parts[window]
    assert rest.startswith("?"), line[:80]
    rest = rest[1:].lstrip(" \t")
    depth = int(re.search(r" (\d+):\S+$", rest).group(1)) if re.search(r" (\d+):\S+$", rest) else -1
    if with_counts:
        cut = rest.index(" { ")
        pred = rest[:cut]
        body = rest[cut + 3:rest.rindex(" }")]
        count = total = 0.0
        for tok, wgt in PAIR_RE.findall(body):
            total += float(wgt)
            # inside the distribution TiMBL does double a backslash
            if tok == pred or tok.replace("\\\\", "\\") == pred:
                count = float(wgt)
        return pred, int(round(count)), int(round(total)), depth
    pred = rest.rsplit(" ", 1)[0] if depth >= 0 else rest
    return pred, 0, 0, depth


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("gguf", type=Path)
    ap.add_argument("--texts", type=Path, nargs="*", default=[])
    ap.add_argument("--windows", type=int, default=1_000_000, help="windows taken from the texts")
    ap.add_argument("--random", type=int, default=200_000, help="extra windows with random tokens")
    ap.add_argument("--count-sample", type=int, default=100_000,
                    help="windows for which the counts are compared (models with counts)")
    ap.add_argument("--workdir", type=Path, required=True)
    ap.add_argument("--reader", type=Path, default=Path(__file__).parent.parent / "native" / "igtree_predict")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()

    from transformers import AutoTokenizer
    cfg = json.loads((args.model_dir / "olifant_config.json").read_text())
    tok = AutoTokenizer.from_pretrained(cfg["tokenizer"])
    window = int(cfg.get("window_size", 4))
    ibase = args.model_dir / cfg["ibase"]
    with ibase.open("rb") as f:
        head = f.read(12_000_000)
    with_counts = re.search(rb"\[\d+\(\d+\{", head) is not None   # the root always has a distribution
    args.workdir.mkdir(parents=True, exist_ok=True)

    windows = make_windows(args.texts, tok, window, args.windows, args.random, args.seed)
    vocab = tok.get_vocab()
    test, ids = args.workdir / "windows.timbl", args.workdir / "windows.ids"
    with test.open("w", encoding="utf-8") as ft, ids.open("w") as fi:
        for w in windows:
            ft.write(" ".join(w) + " ?\n")
            fi.write(" ".join(str(vocab[t]) for t in w) + "\n")
    print(f"{len(windows):,} windows ({args.random:,} with random tokens)", flush=True)

    t0 = time.perf_counter()
    with ids.open() as fi:
        res = subprocess.run([str(args.reader), str(args.gguf)], stdin=fi, capture_output=True, text=True, check=True)
    t_reader = time.perf_counter() - t0
    ours = res.stdout.splitlines()
    assert len(ours) == len(windows), (len(ours), len(windows))

    # Pass 1: predicted token and match depth for every window.
    # Pass 2 (models with counts): the distribution, for a sample of the
    # windows, because TiMBL prints the whole distribution for each one.
    # (About 17 kB per window for a legal model: 100,000 windows are 2 GB.)
    passes = [(False, list(range(len(windows))))]
    if with_counts:
        rng = random.Random(args.seed)
        passes.append((True, sorted(rng.sample(range(len(windows)), min(args.count_sample, len(windows))))))

    rounded = skipped = n = n_counts = diff_tok = diff_depth = diff_count = 0
    depth_hist = [0] * (window + 1)
    examples: list[str] = []
    t0 = time.perf_counter()
    for dist, picked in passes:
        sub, outf = args.workdir / "pass.timbl", args.workdir / "pass.out"
        with sub.open("w", encoding="utf-8") as f:
            for i in picked:
                f.write(" ".join(windows[i]) + " ?\n")
        cmd = ["timbl", f"-{cfg.get('algorithm', 'a1')}", "-i", str(ibase), "-t", str(sub), "-o", str(outf),
               "+vdb+md" if dist else "+vmd"]
        if with_counts:
            cmd.append("+D")
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        with outf.open(encoding="utf-8", newline="\n") as fo:
            k = 0
            for line in fo:
                # TiMBL skips a line it cannot split into window + 1 fields
                # (a token that contains a separator); realign on the echo.
                # TiMBL writes a backslash twice, so compare without doubling.
                echo = [t.replace("\\\\", "\\") for t in line.split(" ", window)[:window]]
                while k < len(picked) and windows[picked[k]] != echo:
                    k += 1
                    skipped += 1
                i = picked[k]
                k += 1
                mine = ours[i]
                pred, count, total, depth = parse_timbl_line(line, window, dist)
                m_tok, m_count, m_total, m_depth = (int(x) for x in mine.split())
                bad = False
                if dist:
                    n_counts += 1
                    # TiMBL prints six significant digits, so large counts
                    # (and totals summed from them) are rounded in its output.
                    if count != m_count or total != m_total:
                        if abs(count - m_count) <= 1e-5 * m_count and abs(total - m_total) <= 1e-5 * m_total:
                            rounded += 1
                        else:
                            diff_count += 1
                            bad = True
                else:
                    n += 1
                    depth_hist[m_depth] += 1
                # `timbl -t` doubles backslashes in the features it echoes, but
                # prints the predicted class as it is (timblserver doubles both).
                ref_tok = vocab.get(pred, -1)
                if ref_tok != m_tok:
                    diff_tok += 1
                    bad = True
                if depth != m_depth:
                    diff_depth += 1
                    bad = True
                if bad and len(examples) < 10:
                    examples.append(f"  timbl: {line.strip()[:150]}\n  ours:  {mine}")
        skipped += len(picked) - k
        print(f"  pass {'with' if dist else 'without'} distributions done, {time.perf_counter() - t0:.0f} s", flush=True)
        outf.unlink()
        sub.unlink()
    t_timbl = time.perf_counter() - t0

    print(f"timbl and comparison {t_timbl:.1f} s, reader {t_reader:.1f} s (including reading the windows)")
    print("matched depth: " + ", ".join(f"{d}: {c:,}" for d, c in enumerate(depth_hist)))
    print(f"different token: {diff_tok:,}   different depth: {diff_depth:,}   of {n:,} windows")
    if with_counts:
        print(f"different counts: {diff_count:,}   of {n_counts:,} sampled windows"
              f" ({rounded:,} more equal only up to TiMBL's six printed digits)")
    if skipped:
        print(f"skipped by timbl: {skipped:,} lines")
    for e in examples:
        print(e)
    return 1 if diff_tok or diff_depth or diff_count else 0   # rounding alone passes


if __name__ == "__main__":
    sys.exit(main())
