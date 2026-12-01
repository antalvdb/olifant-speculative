# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Antal van den Bosch
"""Convert a TiMBL IGTree instance base (.ibase) into a GGUF file.

The GGUF file holds the tree as flat arrays indexed by token ID, so that it can
be memory-mapped and read without TiMBL and without a tokenizer (see
native/olifant_igtree.h and docs/plans/2026-11-12-olifant-llamacpp-integration.md).

Layout: nodes are numbered breadth-first, the root is node 0, and the children
of a node are contiguous and sorted by the token ID on their edge.

  igtree.edge_token     int32[N]    token on the edge from the parent (-1 for the root)
  igtree.default_token  int32[N]    predicted next token at this node (-1: not in the vocabulary)
  igtree.child_offset   int32[N+1]  children of node i are child_offset[i] .. child_offset[i+1]-1
  igtree.default_count  int32[N]    training examples behind the predicted token  (only with counts)
  igtree.total_count    int32[N]    training examples at this node                (only with counts)

Counts are present when the instance base was trained with +D. All arrays are
stored as int32 and read as unsigned where that matters.

Usage:
    python scripts/ibase_to_gguf.py models/olifant-eurlex --output olifant-eurlex.gguf
"""
from __future__ import annotations

import argparse
import json
import mmap
import re
import struct
import time
from array import array
from pathlib import Path

import numpy as np

GGUF_MAGIC, GGUF_VERSION, ALIGN = b"GGUF", 3, 32
T_UINT32, T_INT32, T_BOOL, T_STRING, T_ARRAY, T_UINT64 = 4, 5, 7, 8, 9, 10
GGML_TYPE_I32 = 26

# One match is the opening of a node, "[feature](class[{distribution}]", or
# the closing ")" of a node. Commas, brackets and whitespace carry no extra
# information: the nesting follows from the parentheses.
NODE_RE = re.compile(rb"(\d+)?\((\d+)(?:\{([^}]*)\})?|\)")


def read_header(mm: mmap.mmap) -> tuple[dict, list[str], list[str], int]:
    """Return (header fields, class strings, feature strings, offset of the tree)."""
    header: dict[str, str] = {}
    classes: list[str] = [""]          # TiMBL numbers values from 1
    features: list[str] = [""]
    section = None
    pos = 0
    while True:
        end = mm.find(b"\n", pos)
        line = mm[pos:end].decode("utf-8")
        if line.startswith("("):
            return header, classes, features, pos
        pos = end + 1
        if line.startswith("#"):
            m = re.match(r"# (\w+):? (.*)", line)
            if m:
                header[m.group(1)] = m.group(2).strip()
            if "Version" in line:
                header["Version"] = line[2:].strip()
        elif line in ("Classes", "Features"):
            section = classes if line == "Classes" else features
        elif line and section is not None:
            idx, _, value = line.partition("\t")
            assert int(idx) == len(section), f"unexpected index in {line!r}"
            section.append(value)


def parse_tree(mm: mmap.mmap, start: int, with_counts: bool):
    parent, feat, cls = array("i"), array("i"), array("i")
    cnt, tot = array("q"), array("q")
    stack: list[int] = []
    n = 0
    for m in NODE_RE.finditer(mm, start):
        c = m.group(2)
        if c is None:                  # ")"
            stack.pop()
            continue
        f = m.group(1)
        parent.append(stack[-1] if stack else -1)
        feat.append(int(f) if f else 0)
        ci = int(c)
        cls.append(ci)
        if with_counts:
            d = m.group(3)
            if d is None:
                raise ValueError("node without a distribution in a +D instance base")
            nums = d.replace(b",", b" ").split()
            if len(nums) == 2:
                top = total = int(nums[1])
            else:
                top = total = 0
                for i in range(0, len(nums), 2):
                    w = int(nums[i + 1])
                    total += w
                    if int(nums[i]) == ci:
                        top = w
            cnt.append(top)
            tot.append(total)
        stack.append(n)
        n += 1
        if n % 5_000_000 == 0:
            print(f"  {n:,} nodes", flush=True)
    assert not stack, "unbalanced parentheses"
    as_np = lambda a, t: np.frombuffer(a, dtype=t)
    return (as_np(parent, np.int32), as_np(feat, np.int32), as_np(cls, np.int32),
            as_np(cnt, np.int64) if with_counts else None,
            as_np(tot, np.int64) if with_counts else None)


def token_ids(values: list[str], tokenizer) -> np.ndarray:
    """Token ID per TiMBL value index; -1 when the string is not in the vocabulary."""
    vocab = tokenizer.get_vocab()
    out = np.full(len(values), -1, dtype=np.int32)
    for i, v in enumerate(values[1:], start=1):
        # TiMBL writes every backslash in a value twice: "\u2581\\\\" in the file is
        # the token "\u2581\\", not the (also existing) token with two backslashes.
        tid = vocab.get(v.replace("\\\\", "\\"))
        if tid is None:
            tid = vocab.get(v)
        if tid is not None:
            out[i] = tid
    return out


def vocab_hash(tokenizer) -> int:
    """64-bit FNV-1a over the token strings in ID order, each followed by a newline.

    The reader computes the same hash over the vocabulary of the model it
    drafts for, and refuses a tree that was built for another vocabulary.
    """
    h = 0xCBF29CE484222325
    for piece in tokenizer.convert_ids_to_tokens(list(range(tokenizer.vocab_size))):
        for b in piece.encode("utf-8") + b"\n":
            h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def breadth_first(parent, edge_tok, depth_max: int):
    """Return (order, child_offset): `order[new] = old`, children contiguous and sorted."""
    n = len(parent)
    depth = np.zeros(n, dtype=np.int8)
    for _ in range(depth_max):
        depth[1:] = depth[parent[1:]] + 1
    new_index = np.zeros(n, dtype=np.int64)
    order = [np.zeros(1, dtype=np.int64)]
    base = 1
    for level in range(1, int(depth.max()) + 1):
        nodes = np.nonzero(depth == level)[0]
        nodes = nodes[np.lexsort((edge_tok[nodes], new_index[parent[nodes]]))]
        new_index[nodes] = base + np.arange(len(nodes))
        base += len(nodes)
        order.append(nodes)
    order = np.concatenate(order)
    counts = np.bincount(new_index[parent[1:]], minlength=n)
    child_offset = np.empty(n + 1, dtype=np.int64)
    child_offset[0] = 1
    np.cumsum(counts, out=child_offset[1:])
    child_offset[1:] += 1
    return order, child_offset


class GGUFWriter:
    def __init__(self) -> None:
        self.kv: list[bytes] = []
        self.tensors: list[tuple[str, np.ndarray]] = []

    @staticmethod
    def _s(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def add(self, key: str, vtype: int, value) -> None:
        if vtype == T_STRING:
            body = self._s(value)
        elif vtype == T_ARRAY:           # arrays of int32 only
            body = struct.pack("<IQ", T_INT32, len(value)) + struct.pack(f"<{len(value)}i", *value)
        else:
            body = struct.pack({T_UINT32: "<I", T_INT32: "<i", T_BOOL: "<?", T_UINT64: "<Q"}[vtype], value)
        self.kv.append(self._s(key) + struct.pack("<I", vtype) + body)

    def tensor(self, name: str, data: np.ndarray) -> None:
        self.tensors.append((name, np.ascontiguousarray(data, dtype="<i4")))

    def write(self, path: Path) -> None:
        pad = lambda n: (-n) % ALIGN
        head = GGUF_MAGIC + struct.pack("<IQQ", GGUF_VERSION, len(self.tensors), len(self.kv))
        head += b"".join(self.kv)
        offset = 0
        for name, data in self.tensors:
            head += self._s(name) + struct.pack("<IQIQ", 1, data.size, GGML_TYPE_I32, offset)
            offset += data.nbytes + pad(data.nbytes)
        with path.open("wb") as f:
            f.write(head + b"\0" * pad(len(head)))
            for _, data in self.tensors:
                f.write(data.tobytes())
                f.write(b"\0" * pad(data.nbytes))


def convert(model_dir: Path, output: Path, tokenizer_name: str | None) -> dict:
    from transformers import AutoTokenizer

    cfg = json.loads((model_dir / "olifant_config.json").read_text())
    ibase = model_dir / cfg["ibase"]
    tokenizer_name = tokenizer_name or cfg["tokenizer"]
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    window = int(cfg.get("window_size", 4))

    t0 = time.perf_counter()
    with ibase.open("rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
        header, classes, features, start = read_header(mm)
        if header.get("Status") != "pruned":
            raise ValueError(f"{ibase} is not an IGTree (status {header.get('Status')!r})")
        perm = [int(x) for x in re.findall(r"\d+", header["Permutation"])]
        if sorted(perm) != list(range(1, window + 1)):
            raise ValueError(f"permutation {perm} does not match window size {window}")
        # The root always carries a distribution; the other nodes only with +D.
        probe = mm[start:start + 8_000_000]
        with_counts = re.search(rb"\[\d+\(\d+\{", probe) is not None
        print(f"{ibase.name}: {len(classes) - 1:,} classes, {len(features) - 1:,} feature values, "
              f"permutation {perm}, counts {'yes' if with_counts else 'no'}", flush=True)
        parent, feat, cls, cnt, tot = parse_tree(mm, start, with_counts)
    n_parsed = len(parent)
    print(f"  parsed {n_parsed:,} nodes in {time.perf_counter() - t0:.0f} s", flush=True)

    class_tok, feat_tok = token_ids(classes, tokenizer), token_ids(features, tokenizer)
    edge_tok = feat_tok[feat]
    edge_tok[0] = -1
    default_tok = class_tok[cls]

    # A subtree behind a feature value that is not in the vocabulary can never
    # be reached; drop it.
    keep = np.ones(n_parsed, dtype=bool)
    keep[1:] = edge_tok[1:] >= 0
    for _ in range(window):
        keep[1:] &= keep[parent[1:]]
    dropped = int((~keep).sum())
    if dropped:
        remap = np.cumsum(keep) - 1
        parent = np.where(parent >= 0, remap[np.maximum(parent, 0)], -1)[keep].astype(np.int32)
        edge_tok, default_tok = edge_tok[keep], default_tok[keep]
        if with_counts:
            cnt, tot = cnt[keep], tot[keep]

    order, child_offset = breadth_first(parent, edge_tok, window)
    n = len(order)
    if n + 1 >= 2**31:
        raise ValueError("more than 2^31 nodes: the int32 layout is too small")

    w = GGUFWriter()
    w.add("general.architecture", T_STRING, "olifant-igtree")
    w.add("general.name", T_STRING, model_dir.name)
    w.add("general.alignment", T_UINT32, ALIGN)
    w.add("igtree.format_version", T_UINT32, 1)
    w.add("igtree.window_size", T_UINT32, window)
    w.add("igtree.feature_order", T_ARRAY, [p - 1 for p in perm])   # 0 = oldest token of the window
    w.add("igtree.pad_token_id", T_INT32, int(tokenizer.get_vocab()["_"]))
    w.add("igtree.has_counts", T_BOOL, with_counts)
    w.add("igtree.node_count", T_UINT64, n)
    w.add("igtree.source", T_STRING, ibase.name)
    w.add("igtree.tokenizer", T_STRING, tokenizer_name)
    w.add("igtree.vocab_size", T_UINT32, tokenizer.vocab_size)
    w.add("igtree.vocab_hash", T_UINT64, vocab_hash(tokenizer))
    w.tensor("igtree.edge_token", edge_tok[order])
    w.tensor("igtree.default_token", default_tok[order])
    w.tensor("igtree.child_offset", child_offset.astype(np.uint32).view(np.int32))
    if with_counts:
        if int(tot.max()) >= 2**32:
            raise ValueError("a count exceeds 32 bits")
        w.tensor("igtree.default_count", cnt[order].astype(np.uint32).view(np.int32))
        w.tensor("igtree.total_count", tot[order].astype(np.uint32).view(np.int32))
    w.write(output)

    stats = dict(model=model_dir.name, ibase_bytes=ibase.stat().st_size, gguf_bytes=output.stat().st_size,
                 nodes=n, nodes_dropped=dropped, counts=with_counts,
                 classes_not_in_vocab=int((class_tok[1:] < 0).sum()),
                 features_not_in_vocab=int((feat_tok[1:] < 0).sum()),
                 seconds=round(time.perf_counter() - t0, 1))
    print("  " + json.dumps(stats), flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path, help="folder with olifant_config.json and the .ibase")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--tokenizer", help="override the tokenizer named in olifant_config.json")
    args = ap.parse_args()
    convert(args.model_dir, args.output, args.tokenizer)


if __name__ == "__main__":
    main()
