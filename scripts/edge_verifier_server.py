"""Stateful verifier server for the edge-drafter study (Mac Studio, MLX).

The interface the public APIs lack (see docs/plans/2026-10-20-edge-draft-api-verifier.md):
the server keeps the session's KV cache, so a verification round sends only the
draft token ids up and gets back "accepted n, next token" down, and costs one
forward pass over 1 + k tokens regardless of context length.

Newline-delimited JSON over TCP, one session per connection:

  {"op": "open", "user": str}
      -> {"ids": prompt ids, "pending": first output id, "eos": [ids], "t": s}
  {"op": "verify", "draft": [ids]}
      -> {"n": accepted count, "next": correction or bonus id, "t": s}
  {"op": "generate", "user": str, "max_tokens": int, "draft": "none"|"pld", "k": int}
      -> one {"tok": [ids]} line per forward pass, then {"done": true, ...}
         (server-only baselines: plain greedy streaming, server-side prompt lookup)

`t` is the server's compute time for the request, so clients can split their
wall time into server, network and drafting. Greedy throughout: edge-drafted
output is identical to plain greedy decoding by construction.

Two backends with opposite cost profiles on this M1 Max (2026-10-20):
  mlx  4-bit, 16 ms for a 1-token pass but about 6x that for 6 to 32 tokens
  hf   fp16 PyTorch on MPS, 77 ms for 1 token, 1.4x for 16, 2.7x for 64 (the
       flat profile of a data-centre GPU)

    python scripts/edge_verifier_server.py [--backend mlx|hf] [--host 127.0.0.1] [--port 7311]
"""
from __future__ import annotations

import argparse
import json
import logging
import socketserver
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from olifant_speculative.draft_models.prompt_lookup_ref import PromptLookupRefDraftModel  # noqa: E402

MODELS = {"mlx": "mlx-community/Mistral-7B-Instruct-v0.2-4bit",
          "hf": "mistralai/Mistral-7B-Instruct-v0.2"}
logger = logging.getLogger("edge_verifier")
VERIFIER = None


class HFVerifier:
    """MLXKVVerifier's single-pass interface on a transformers model (fp16, MPS).

    The pending token is folded into the next verify pass, as in MLXKVVerifier,
    so every step is one forward pass over 1 + k tokens."""

    def __init__(self, model_name):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        # Load straight onto the device (needs accelerate): loading on the CPU
        # and moving leaves a second resident copy, 21 GB for a 7B model.
        self._model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=torch.float16, device_map=self.device).eval()

    def _forward(self, ids, cache):
        with self._torch.no_grad():
            x = self._torch.tensor([ids], device=self.device)
            return self._model(x, past_key_values=cache, use_cache=True).logits[0]

    def prefill(self, context_ids):
        from transformers import DynamicCache

        cache = DynamicCache()
        logits = self._forward(context_ids, cache)
        return cache, int(logits[-1].argmax())

    def verify_and_advance(self, pending, draft_ids, cache):
        n = cache.get_seq_length()
        preds = self._forward([pending] + list(draft_ids), cache).argmax(-1).tolist()
        accepted = []
        for j, d in enumerate(draft_ids):
            if preds[j] != d:
                cache.crop(n + 1 + j)
                return accepted, preds[j]
            accepted.append(d)
        return accepted, preds[-1]

    def release(self):
        # The MPS allocator otherwise keeps every session's buffers: 21 GB and
        # swapping after a handful of prompts.
        import gc

        gc.collect()
        if self.device == "mps":
            self._torch.mps.empty_cache()

    def _eos_ids(self):
        eos = self._model.generation_config.eos_token_id
        return {self.tokenizer.eos_token_id, *(eos if isinstance(eos, list) else [eos])} - {None}


def chat_ids(user: str) -> list[int]:
    out = VERIFIER.tokenizer.apply_chat_template(
        [{"role": "user", "content": user}], add_generation_prompt=True)
    # transformers 5 can return a BatchEncoding instead of a list.
    return list(out["input_ids"] if hasattr(out, "keys") else out)


class Session(socketserver.StreamRequestHandler):
    def send(self, obj):
        self.wfile.write((json.dumps(obj, separators=(",", ":")) + "\n").encode())
        self.wfile.flush()

    def handle(self):
        self.cache = self.pending = None
        try:
            self.serve_session()
        finally:
            self.cache = None
            release = getattr(VERIFIER, "release", None)
            if release:
                release()

    def serve_session(self):
        for line in self.rfile:
            msg = json.loads(line)
            op = msg["op"]
            if op == "open":
                self.op_open(msg)
            elif op == "verify":
                self.op_verify(msg)
            elif op == "generate":
                self.op_generate(msg)
            else:
                self.send({"error": f"unknown op {op!r}"})

    def op_open(self, msg):
        t0 = time.perf_counter()
        ids = chat_ids(msg["user"])
        self.cache, self.pending = VERIFIER.prefill(ids)
        self.send({"ids": ids, "pending": self.pending, "eos": sorted(VERIFIER._eos_ids()),
                   "t": time.perf_counter() - t0})

    def op_verify(self, msg):
        t0 = time.perf_counter()
        accepted, nxt = VERIFIER.verify_and_advance(self.pending, msg["draft"], self.cache)
        self.pending = nxt
        self.send({"n": len(accepted), "next": nxt, "t": time.perf_counter() - t0})

    def op_generate(self, msg):
        t0 = time.perf_counter()
        seq = chat_ids(msg["user"])
        n_prompt = len(seq)
        eos = VERIFIER._eos_ids()
        drafter = PromptLookupRefDraftModel(3, "recent") if msg.get("draft") == "pld" else None
        k, max_tokens = msg.get("k", 0), msg["max_tokens"]
        cache, pending = VERIFIER.prefill(seq)
        seq.append(pending)
        self.send({"tok": [pending]})
        steps = proposed = 0
        while len(seq) - n_prompt < max_tokens and pending not in eos:
            draft = []
            if drafter:
                draft = drafter.draft_ids(seq, min(k, max_tokens - (len(seq) - n_prompt)))
            accepted, pending = VERIFIER.verify_and_advance(pending, draft, cache)
            steps += 1
            proposed += len(draft)
            eos_at = next((i for i, t in enumerate(accepted) if t in eos), None)
            new = accepted[: eos_at + 1] if eos_at is not None else accepted + [pending]
            seq.extend(new)
            self.send({"tok": new})
            if eos_at is not None:
                break
        self.send({"done": True, "steps": steps, "proposed": proposed,
                   "t": time.perf_counter() - t0})


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7311)
    ap.add_argument("--backend", choices=list(MODELS), default="mlx")
    ap.add_argument("--model", help="default: per backend, see MODELS")
    args = ap.parse_args()
    args.model = args.model or MODELS[args.backend]
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    global VERIFIER
    if args.backend == "mlx":
        from olifant_speculative.verifier_mlx_kv import MLXKVVerifier
        VERIFIER = MLXKVVerifier(args.model)
    else:
        VERIFIER = HFVerifier(args.model)
    # Warm up kernels so the first measured session is not penalised.
    cache, pending = VERIFIER.prefill(chat_ids("Hello"))
    VERIFIER.verify_and_advance(pending, [pending] * 8, cache)
    # Neither backend is thread-safe; the study runs one session at a time, so the
    # threading server only keeps a stale connection from blocking a new one.
    with Server((args.host, args.port), Session) as srv:
        logger.info("serving %s on %s:%d", args.model, args.host, args.port)
        srv.serve_forever()


if __name__ == "__main__":
    main()
