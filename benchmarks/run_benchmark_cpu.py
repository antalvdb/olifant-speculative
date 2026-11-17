#!/usr/bin/env python3
"""
CPU-only speculative decoding benchmark (llama.cpp verifier, no GPU layers).

Tests the claim that Olifant speculation speeds up a big model that itself
runs on a CPU. The verifier is a 4-bit GGUF model evaluated by llama.cpp with
n_gpu_layers=0. Decoding logic mirrors KVSpeculativeDecoder: the first draft
token is checked against logits already in hand, a k-token pass verifies the
rest, and a 1-token pass appends the correction.

Conditions are interleaved per prompt (plain, then each k), so background load
on the machine affects all conditions of a prompt alike.

Usage:
    .venv-cpu/bin/python benchmarks/run_benchmark_cpu.py width
    .venv-cpu/bin/python benchmarks/run_benchmark_cpu.py bench \\
        --tasks legal medical general_text --n-prompts 100 --threads 6
"""
from __future__ import annotations

import argparse
import csv
import json
import glob
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import numpy as np

DEFAULT_GGUF = (
    "~/.cache/huggingface/hub/models--TheBloke--Mistral-7B-v0.1-GGUF/"
    "snapshots/*/mistral-7b-v0.1.Q4_K_M.gguf"
)
TASK_MODEL = {
    "legal": "models/olifant-eurlex-nodist",
    "medical": "models/olifant-pubmed-nodist",
    "general_text": "models/olifant-fineweb-nodist",
}


GPU_LAYERS = 0   # set by --gpu-layers; 0 = CPU only, -1 = all layers on the GPU


def load_llm(path: str, threads: int, n_ctx: int = 1024):
    from llama_cpp import Llama

    hits = glob.glob(os.path.expanduser(path))
    if not hits:
        sys.exit(f"GGUF not found: {path}")
    return Llama(
        model_path=hits[0],
        n_ctx=n_ctx,
        n_batch=64,
        n_threads=threads,
        n_threads_batch=threads,
        n_gpu_layers=GPU_LAYERS,         # 0 = CPU only
        offload_kqv=GPU_LAYERS != 0,     # on CPU, keep the KV cache there too
        logits_all=True,     # logits for every position of a k-token pass
        verbose=False,
    )


class GatedOlifant:
    """Olifant drafting with a confidence gate.

    Talks to its own timblserver started with +vmd (and +vdb when the instance
    base stores distributions), so each prediction comes with the IGTree match
    depth (0..window) and optionally the probability of the predicted token.
    A draft stops at the first token below `min_depth`, `min_prob` or
    `min_count` (training examples behind the predicted token).
    """

    def __init__(self, model_dir: str, tokenizer, with_prob: bool = False):
        import json, shutil, socket, subprocess
        cfg = json.loads((Path(model_dir) / "olifant_config.json").read_text())
        self.tok, self.window = tokenizer, int(cfg.get("window_size", 4))
        self.with_prob = with_prob
        with socket.socket() as sk:
            sk.bind(("", 0))
            port = sk.getsockname()[1]
        cmd = [shutil.which("timblserver"), f"-{cfg.get('algorithm', 'a1')}", "-i",
               str(Path(model_dir) / cfg["ibase"]), "-S", str(port), "--daemonize=no",
               "+vdb+md" if with_prob else "+vmd"]
        if with_prob:
            cmd.append("+D")
        self.proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        while True:   # keep the first connection: a connect-and-close kills the server on Linux
            if self.proc.poll() is not None:
                raise RuntimeError(f"timblserver exited ({self.proc.returncode})")
            try:
                self.sock = socket.create_connection(("localhost", port), timeout=2.0)
                break
            except OSError:
                time.sleep(0.25)
        self.sock.settimeout(60.0)
        self.buf = b""
        self._line()
        self.min_depth, self.min_prob, self.min_count = 0, 0.0, 0

    def _line(self) -> str:
        while b"\n" not in self.buf:
            chunk = self.sock.recv(1 << 16)
            if not chunk:
                raise ConnectionError("timblserver closed the connection")
            self.buf += chunk
        line, _, self.buf = self.buf.partition(b"\n")
        return line.decode("utf-8", errors="replace")

    def predict(self, window: list[str]):
        import re
        self.sock.sendall(("c " + " ".join(window) + " ?\n").encode("utf-8"))
        line = self._line()
        m = re.match(r"CATEGORY \{(.+?)\}", line)
        if not m:
            return None, 0, 0.0, 0.0
        label = m.group(1).strip()
        d = re.search(r"MATCH_DEPTH \{(\d+)\}", line)
        depth = int(d.group(1)) if d else 0
        prob, top = 1.0, 0.0
        if self.with_prob:
            body = re.search(r"DISTRIBUTION \{ (.*?) \}", line)
            pairs = re.findall(r"(\S+) ([0-9.e+]+)(?:,|$)", body.group(1)) if body else []
            total = sum(float(w) for _, w in pairs)
            top = next((float(w) for t, w in pairs if t == label), 0.0)
            prob = top / total if total else 0.0
        # timblserver writes every backslash in a class label twice; undo
        # that so the label is the tokenizer's own token again.
        return label.replace("\\\\", "\\"), depth, prob, top

    def draft_ids(self, context_ids: list[int], k: int) -> list[int]:
        window = self.tok.convert_ids_to_tokens(context_ids[-self.window:])
        window = ["_"] * (self.window - len(window)) + window
        out: list[int] = []
        for _ in range(k):
            label, depth, prob, count = self.predict(window)
            if (label is None or depth < self.min_depth or prob < self.min_prob
                    or count < self.min_count):
                break
            tid = self.tok.convert_tokens_to_ids(label)
            if tid is None or tid == self.tok.unk_token_id:
                break
            out.append(tid)
            window = window[1:] + [label]
        return out

    def close(self) -> None:
        try:
            self.sock.close()
            self.proc.terminate()
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


class CPUDecoder:
    def __init__(self, llm, tokenizer, draft=None):
        self.llm, self.tok, self.draft = llm, tokenizer, draft

    def generate_merged(self, prompt: str, max_tokens: int, k: int = 0) -> dict:
        """Leaner loop: the correction token is evaluated together with the next
        draft, in one pass of width 1 + draft length. With an empty draft (no
        draft model, or the gate declined) the step is a plain 1-token pass.
        """
        llm = self.llm
        ctx = self.tok.encode(prompt, add_special_tokens=True)
        n_prompt = len(ctx)
        llm.reset()
        t0 = time.perf_counter()
        llm.eval(ctx)
        t_prefill = time.perf_counter() - t0
        margins: list[float] = []

        def margin(row: int) -> None:
            if self.draft is None:
                top2 = np.partition(llm.scores[row], -2)[-2:]
                margins.append(float(top2[1] - top2[0]))

        margin(llm.n_tokens - 1)
        pending = self._argmax_last()      # emitted, not yet evaluated
        ctx.append(pending)
        n_gen, n_steps, n_prop, n_acc, n_wide, t_draft = 1, 1, 0, 0, 0, 0.0
        eos = self.tok.eos_token_id
        while n_gen < max_tokens and pending != eos:
            n_steps += 1
            draft: list[int] = []
            if self.draft is not None and k > 0:
                td = time.perf_counter()
                draft = self.draft.draft_ids(ctx, min(k, max_tokens - n_gen))
                t_draft += time.perf_counter() - td
            n_prop += len(draft)
            n_wide += bool(draft)
            base = llm.n_tokens
            llm.eval([pending] + draft)    # scores[base + j] predicts draft[j]
            acc = 0
            while acc < len(draft) and int(np.argmax(llm.scores[base + acc])) == draft[acc]:
                acc += 1
            margin(base + acc)
            pending = int(np.argmax(llm.scores[base + acc]))
            llm.n_tokens = base + 1 + acc  # roll back the rejected tail
            ctx.extend(draft[:acc])
            ctx.append(pending)
            n_acc += acc
            n_gen += acc + 1
        wall = time.perf_counter() - t0
        return dict(
            ids=ctx[n_prompt:n_prompt + max_tokens], n_gen=n_gen, n_steps=n_steps,
            n_prop=n_prop, n_acc=n_acc, n_wide=n_wide, wall=wall, prefill=t_prefill,
            draft_time=t_draft, n_prompt=n_prompt, margins=margins,
        )

    def _argmax_last(self) -> int:
        return int(np.argmax(self.llm.scores[self.llm.n_tokens - 1]))

    def generate(self, prompt: str, max_tokens: int, k: int = 0) -> dict:
        llm = self.llm
        ctx = self.tok.encode(prompt, add_special_tokens=True)
        n_prompt = len(ctx)
        llm.reset()
        t0 = time.perf_counter()
        llm.eval(ctx)
        t_prefill = time.perf_counter() - t0
        nxt = self._argmax_last()          # verifier's next token, already paid for
        margins: list[float] = []          # plain only: top1 - top2 logit per token

        n_gen = n_steps = n_prop = n_acc = n_wide = 0
        t_draft = 0.0
        eos = self.tok.eos_token_id
        while n_gen < max_tokens:
            n_steps += 1
            draft: list[int] = []
            if self.draft is not None and k > 0:
                td = time.perf_counter()
                draft = self.draft.draft_ids(ctx, min(k, max_tokens - n_gen))
                t_draft += time.perf_counter() - td
            n_prop += len(draft)

            accepted: list[int] = []
            if draft and draft[0] == nxt:
                base = llm.n_tokens
                llm.eval(draft)            # one wide pass over all draft tokens
                n_wide += 1
                accepted = [draft[0]]
                correction = None
                for j in range(1, len(draft)):
                    pred = int(np.argmax(llm.scores[base + j - 1]))
                    if pred != draft[j]:
                        correction = pred
                        llm.n_tokens = base + j   # roll the KV cache back
                        break
                    accepted.append(draft[j])
                if correction is None:
                    correction = int(np.argmax(llm.scores[base + len(draft) - 1]))
            else:
                correction = nxt
                if self.draft is None:
                    top2 = np.partition(llm.scores[llm.n_tokens - 1], -2)[-2:]
                    margins.append(float(top2[1] - top2[0]))

            ctx.extend(accepted)
            ctx.append(correction)
            n_acc += len(accepted)
            n_gen += len(accepted) + 1
            if correction == eos or n_gen >= max_tokens:
                break
            llm.eval([correction])
            nxt = self._argmax_last()

        wall = time.perf_counter() - t0
        ids = ctx[n_prompt:n_prompt + max_tokens]
        return dict(
            ids=ids, n_gen=n_gen, n_steps=n_steps, n_prop=n_prop, n_acc=n_acc,
            n_wide=n_wide, wall=wall, prefill=t_prefill, draft_time=t_draft,
            n_prompt=n_prompt, margins=margins,
        )


def load_prompts(task: str, n: int, prompts_file: str | None):
    """Benchmark prompts, from a JSON kit (offline) or the dataset loaders."""
    if prompts_file:
        import json
        from collections import namedtuple
        Prompt = namedtuple("Prompt", "id text task")
        rows = [r for r in json.load(open(prompts_file)) if r["task"] == task][:n]
        return [Prompt(r["id"], r["prompt"], task) for r in rows]
    from olifant_speculative.benchmark.datasets import (
        load_general_text_prompts, load_legal_prompts, load_medical_prompts,
    )
    return {"legal": load_legal_prompts, "medical": load_medical_prompts,
            "general_text": load_general_text_prompts}[task](n=n)


def cmd_width(args) -> None:
    """Cost of one verifier pass as a function of its width in tokens."""
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    llm = load_llm(args.gguf, args.threads)
    context = tok.encode(
        "The Commission shall adopt implementing acts laying down the rules. " * 12
    )
    filler = tok.encode(
        "of the European Parliament and of the Council on the protection of "
        "natural persons with regard to the processing of personal data and",
        add_special_tokens=False,
    )
    llm.reset()
    llm.eval(context)
    n0 = llm.n_tokens
    print(f"threads={args.threads} context={n0} tokens")
    base = None
    for width in [1, 2, 3, 4, 5, 6, 8, 11, 16, 32]:
        ids = filler[:width]
        times = []
        for rep in range(args.reps + 2):
            llm.n_tokens = n0
            t = time.perf_counter()
            llm.eval(ids)
            if rep >= 2:
                times.append(time.perf_counter() - t)
        ms = float(np.median(times)) * 1000; mn = min(times) * 1000
        base = base or ms
        print(f"width {width:>3}: {ms:8.1f} ms/pass  {ms / base:5.2f}x width-1  "
              f"{ms / width:7.1f} ms/token  (min {mn:7.1f} ms)", flush=True)


def cmd_bench(args) -> None:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    llm = load_llm(args.gguf, args.threads)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)

    done: set[tuple[str, str, int]] = set()
    if out.exists():
        with open(out, newline="") as fh:
            for row in csv.DictReader(fh):
                done.add((row["task"], row["prompt_id"], int(row["k"])))
    fields = [
        "strategy", "task", "k", "prompt_id", "tokens_per_second",
        "decode_tokens_per_second", "acceptance_rate", "mean_accepted_length",
        "n_tokens_generated", "n_steps", "n_wide_passes", "wall_time_seconds",
        "prefill_seconds", "draft_seconds", "n_prompt_tokens",
        "identical_to_plain", "first_diff", "first_diff_margin", "threads", "timestamp",
    ]
    fh = open(out, "a", newline="")
    writer = csv.DictWriter(fh, fieldnames=fields)
    if not done:
        writer.writeheader()

    for task in args.tasks:
        prompts = load_prompts(task, args.n_prompts, args.prompts_file)
        draft = GatedOlifant(TASK_MODEL[task], tok)   # no gate set: plain top-1 drafting
        draft.draft_ids(tok.encode("The first query loads the model"), 1)  # load ibase
        spec = CPUDecoder(llm, tok, draft)
        plain = CPUDecoder(llm, tok, None)
        if task == args.tasks[0]:
            plain.generate(prompts[0].text, 20)  # warm-up
        for i, p in enumerate(prompts):
            ks = [0] + args.k
            if all((task, p.id, k) in done for k in ks):
                continue
            ref = None
            for k in ks:
                ts = time.time()
                r = (plain if k == 0 else spec).generate(p.text, args.max_tokens, k)
                if k == 0:
                    ref, ref_margins = r["ids"], r["margins"]
                    same, diff, dmargin = "", "", ""
                else:
                    same = int(r["ids"] == ref)
                    diff = next(
                        (j for j, (a, b) in enumerate(zip(r["ids"], ref)) if a != b),
                        "",
                    )
                    dmargin = ref_margins[diff] if diff != "" else ""
                decode = max(r["wall"] - r["prefill"], 1e-9)
                writer.writerow(dict(
                    strategy="plain" if k == 0 else f"olifant-{task}",
                    task=task, k=k, prompt_id=p.id,
                    tokens_per_second=r["n_gen"] / r["wall"],
                    decode_tokens_per_second=r["n_gen"] / decode,
                    acceptance_rate=r["n_acc"] / r["n_prop"] if r["n_prop"] else 0.0,
                    mean_accepted_length=r["n_acc"] / max(r["n_steps"], 1),
                    n_tokens_generated=r["n_gen"], n_steps=r["n_steps"],
                    n_wide_passes=r["n_wide"], wall_time_seconds=r["wall"],
                    prefill_seconds=r["prefill"], draft_seconds=r["draft_time"],
                    n_prompt_tokens=r["n_prompt"], identical_to_plain=same,
                    first_diff=diff, first_diff_margin=dmargin, threads=args.threads, timestamp=ts,
                ))
                fh.flush()
            print(f"{task} {i + 1}/{len(prompts)} {p.id}", flush=True)
        draft.close()
    fh.close()


def cmd_variants(args) -> None:
    """Decoder variants on one task, interleaved per prompt.

    A variant is  mode:k[:dN][:pX][:cN]  e.g. lazy:3, merged:5:d4, merged:5:p0.8:c5
    (d = minimum IGTree match depth, p = minimum probability, c = minimum
    number of training examples behind the predicted token; p and c need the
    instance base with distributions, given by --dist-model).
    """
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    llm = load_llm(args.gguf, args.threads)
    task = args.tasks[0]
    prompts = load_prompts(task, args.n_prompts, args.prompts_file)

    specs = []
    for v in args.variants:
        parts = v.split(":")
        spec = dict(name=v, mode=parts[0], k=int(parts[1]), depth=0, prob=0.0, count=0)
        for extra in parts[2:]:
            if extra[0] == "d":
                spec["depth"] = int(extra[1:])
            elif extra[0] == "p":
                spec["prob"] = float(extra[1:])
            elif extra[0] == "c":
                spec["count"] = int(extra[1:])
        specs.append(spec)
    depth_draft = GatedOlifant(args.model or TASK_MODEL[task], tok)
    prob_draft = None
    if any(sp["prob"] > 0 or sp["count"] > 0 for sp in specs):
        prob_draft = GatedOlifant(args.dist_model, tok, with_prob=True)
    for d in (depth_draft, prob_draft):
        if d is not None:
            d.draft_ids(tok.encode("The first query loads the model"), 1)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out, newline="") as fh:
            done = {(r["prompt_id"], r["variant"]) for r in csv.DictReader(fh)}
    fields = ["variant", "mode", "k", "min_depth", "min_prob", "min_count", "task", "prompt_id",
              "tokens_per_second", "acceptance_rate", "n_tokens_generated", "n_steps",
              "n_draft_passes", "n_proposed", "wall_time_seconds", "prefill_seconds",
              "draft_seconds", "identical_to_plain", "first_diff", "first_diff_margin",
              "threads", "timestamp"]
    fh = open(out, "a", newline="")
    writer = csv.DictWriter(fh, fieldnames=fields)
    if not done:
        writer.writeheader()
    # generated texts, one JSON line per generation, for comparing outputs afterwards
    texts = open(out.with_suffix(".texts.jsonl"), "a")
    plain = CPUDecoder(llm, tok, None)
    plain.generate(prompts[0].text, 20)  # warm-up
    names = ["plain"] + [sp["name"] for sp in specs]
    for i, p in enumerate(prompts):
        if all((p.id, n) in done for n in names):
            continue
        ts = time.time()
        ref = plain.generate(p.text, args.max_tokens, 0)
        rows = [("plain", dict(mode="plain", k=0, depth=0, prob=0.0, count=0), ref, ts)]
        for sp in specs:
            draft = prob_draft if sp["prob"] > 0 or sp["count"] > 0 else depth_draft
            draft.min_depth, draft.min_prob, draft.min_count = sp["depth"], sp["prob"], sp["count"]
            dec = CPUDecoder(llm, tok, draft)
            ts = time.time()
            gen = dec.generate_merged if sp["mode"] == "merged" else dec.generate
            rows.append((sp["name"], sp, gen(p.text, args.max_tokens, sp["k"]), ts))
        for name, sp, r, ts in rows:
            same = diff = dmargin = ""
            if name != "plain":
                same = int(r["ids"] == ref["ids"])
                diff = next((j for j, (a, b) in enumerate(zip(r["ids"], ref["ids"])) if a != b), "")
                dmargin = ref["margins"][diff] if diff != "" and diff < len(ref["margins"]) else ""
            writer.writerow(dict(
                variant=name, mode=sp["mode"], k=sp["k"], min_depth=sp["depth"],
                min_prob=sp["prob"], min_count=sp["count"], task=task, prompt_id=p.id,
                tokens_per_second=r["n_gen"] / r["wall"],
                acceptance_rate=r["n_acc"] / r["n_prop"] if r["n_prop"] else 0.0,
                n_tokens_generated=r["n_gen"], n_steps=r["n_steps"],
                n_draft_passes=r["n_wide"], n_proposed=r["n_prop"],
                wall_time_seconds=r["wall"], prefill_seconds=r["prefill"],
                draft_seconds=r["draft_time"], identical_to_plain=same, first_diff=diff,
                first_diff_margin=dmargin, threads=args.threads, timestamp=ts,
            ))
            texts.write(json.dumps(dict(variant=name, prompt_id=p.id, first_diff=diff,
                                        text=tok.decode(r["ids"]))) + "\n")
        fh.flush()
        texts.flush()
        print(f"{task} {i + 1}/{len(prompts)} {p.id}", flush=True)
    fh.close()
    texts.close()
    for d in (depth_draft, prob_draft):
        if d is not None:
            d.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["width", "bench", "variants"])
    ap.add_argument("--prompts-file", default=None,
                    help="JSON kit with prompts (snellius/benchmark_prompts.json); avoids dataset downloads")
    ap.add_argument("--variants", nargs="+", default=["lazy:3", "merged:3"])
    ap.add_argument("--model", default=None, help="Olifant model dir (default: by task)")
    ap.add_argument("--dist-model", default="models/olifant-eurlex",
                    help="Olifant model dir with stored distributions (for p gates)")
    ap.add_argument("--gguf", default=DEFAULT_GGUF)
    ap.add_argument("--tokenizer", default="mistralai/Mistral-7B-v0.1")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--gpu-layers", type=int, default=0,
                    help="layers of the big model on the GPU (0 = CPU only, -1 = all)")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--tasks", nargs="+", default=["legal", "medical", "general_text"])
    ap.add_argument("--k", nargs="+", type=int, default=[3, 5, 8])
    ap.add_argument("--n-prompts", type=int, default=100)
    ap.add_argument("--max-tokens", type=int, default=100)
    ap.add_argument("--output", default="results/results_cpu_llamacpp.csv")
    args = ap.parse_args()
    global GPU_LAYERS
    GPU_LAYERS = args.gpu_layers
    {"width": cmd_width, "bench": cmd_bench, "variants": cmd_variants}[args.mode](args)


if __name__ == "__main__":
    main()
