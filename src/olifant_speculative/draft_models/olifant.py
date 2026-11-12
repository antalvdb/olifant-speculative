from __future__ import annotations

import atexit
import json
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .base import DraftToken

logger = logging.getLogger(__name__)

# Global registry of all live timblserver subprocesses so they can be
# terminated on SIGTERM or normal exit even if close() was never called.
_live_procs: list[subprocess.Popen] = []

def _kill_all_timblservers() -> None:
    for proc in _live_procs:
        try:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=3)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass

atexit.register(_kill_all_timblservers)

def _sigterm_handler(signum, frame) -> None:
    _kill_all_timblservers()
    raise SystemExit(0)

signal.signal(signal.SIGTERM, _sigterm_handler)


class _TiMBLServer:
    """Manages a persistent timblserver process and a long-lived TCP connection.

    timblserver loads the ibase once (~90 s for large models) and then responds
    to classify queries in milliseconds.  A single connection is kept open for
    all queries; the server handles as many queries per connection as needed.

    Protocol (TCP, default):
      Send:    ``c <f1> <f2> ... <fN> ?\\n``
      Receive: ``CATEGORY {<label>}\\n``   (or ``ERROR { ... }\\n``)
    """

    def __init__(
        self,
        timblserver_bin: str,
        ibase: Path,
        algorithm: str,
        distribution: bool = False,
        verbose_dist: bool = False,
    ) -> None:
        self._timblserver_bin = timblserver_bin
        self._ibase = ibase
        self._algorithm = algorithm
        self._distribution = distribution
        self._verbose_dist = verbose_dist

        with socket.socket() as s:
            s.bind(("", 0))
            self._port: int = s.getsockname()[1]

        self._start_process()
        self._connect()

    # ── startup helpers ───────────────────────────────────────────────────────

    def _start_process(self) -> None:
        cmd = [
            self._timblserver_bin,
            f"-{self._algorithm}",
            "-i", str(self._ibase),
            "-S", str(self._port),
            "--daemonize=no",
        ]
        if self._distribution:
            cmd.append("+D")
        if self._verbose_dist:
            # Requires an ibase built with stored distributions; adds
            # "DISTRIBUTION { tok w, ... }" to every classify response.
            cmd.extend(["+D", "+vdb"])
        logger.info(
            "Starting timblserver (loading ibase — may take 1–2 min): %s",
            " ".join(cmd),
        )
        self._proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        _live_procs.append(self._proc)
        self._wait_ready(timeout=180.0)
        logger.info("timblserver ready on port %d.", self._port)

    def _connect(self) -> None:
        self._sock = getattr(self, "_ready_sock", None) or socket.create_connection(
            ("localhost", self._port), timeout=10.0
        )
        self._ready_sock = None
        self._sock.settimeout(30.0)
        self._recv_buf = b""
        self._read_line()  # consume "Welcome to the Timbl server.\n"

    def _reconnect(self) -> None:
        """Close the dead socket; restart the server process if needed, then reconnect."""
        try:
            self._sock.close()
        except Exception:
            pass
        self._recv_buf = b""

        if self._proc.poll() is not None:
            logger.warning(
                "timblserver process died (rc=%d) — restarting...", self._proc.returncode
            )
            self._start_process()

        self._connect()

    # ── connection helpers ────────────────────────────────────────────────────

    def _wait_ready(self, timeout: float) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                raise RuntimeError(
                    f"timblserver exited unexpectedly (rc={self._proc.returncode})."
                )
            try:
                # Keep this connection for _connect(): on Linux, timblserver
                # aborts ("unable to create working client") when a client
                # connects and closes at once.
                self._ready_sock = socket.create_connection(
                    ("localhost", self._port), timeout=1.0
                )
                return
            except (ConnectionRefusedError, OSError):
                time.sleep(0.5)
        raise RuntimeError(
            f"timblserver did not become reachable on port {self._port} "
            f"within {timeout:.0f} s."
        )

    def _read_line(self) -> str:
        """Read one ``\\n``-terminated line from the persistent socket."""
        while b"\n" not in self._recv_buf:
            chunk = self._sock.recv(4096)
            if not chunk:
                raise ConnectionError("timblserver closed the connection unexpectedly.")
            self._recv_buf += chunk
        idx = self._recv_buf.index(b"\n")
        line = self._recv_buf[:idx].decode("utf-8", errors="replace")
        self._recv_buf = self._recv_buf[idx + 1:]
        return line

    # ── public interface ──────────────────────────────────────────────────────

    def classify(self, features: list[str], timeout: float = 30.0) -> str | None:
        """Send one instance and return the predicted label (or None on error)."""
        query = "c " + " ".join(features) + " ?\n"
        for attempt in range(2):
            try:
                self._sock.settimeout(timeout)
                self._sock.sendall(query.encode("utf-8"))
                line = self._read_line()
                return self._parse_response(line)
            except Exception as exc:
                if attempt == 0:
                    logger.warning("timblserver classify error: %s — reconnecting...", exc)
                    try:
                        self._reconnect()
                    except Exception as reconnect_exc:
                        logger.warning("timblserver reconnect failed: %s", reconnect_exc)
                        return None
                else:
                    logger.warning("timblserver classify error after reconnect: %s", exc)
        return None

    @staticmethod
    def _parse_response(line: str) -> str | None:
        m = re.search(r"CATEGORY \{(.+?)\}", line)
        if m:
            return m.group(1).strip()
        return None

    _DIST_PAIR_RE = re.compile(r"(\S+) (\d+(?:\.\d+)?(?:e[+-]?\d+)?)[,}]")

    def classify_dist(
        self, features: list[str], timeout: float = 30.0
    ) -> tuple[str | None, dict[str, float]]:
        """Send one instance; return (label, normalised distribution).

        Requires the server to run with verbose_dist=True. Returns (None, {})
        on error and (label, {}) if the response carries no distribution.
        """
        query = "c " + " ".join(features) + " ?\n"
        for attempt in range(2):
            try:
                self._sock.settimeout(timeout)
                self._sock.sendall(query.encode("utf-8"))
                line = self._read_line()
                label = self._parse_response(line)
                dist: dict[str, float] = {}
                m = re.search(r"DISTRIBUTION \{ (.*)\}", line)
                if m:
                    pairs = self._DIST_PAIR_RE.findall(m.group(1) + "}")
                    total = sum(float(w) for _, w in pairs)
                    if total > 0:
                        dist = {tok: float(w) / total for tok, w in pairs}
                return label, dist
            except Exception as exc:
                if attempt == 0:
                    logger.warning("timblserver classify_dist error: %s — reconnecting...", exc)
                    try:
                        self._reconnect()
                    except Exception as reconnect_exc:
                        logger.warning("timblserver reconnect failed: %s", reconnect_exc)
                        return None, {}
                else:
                    logger.warning("timblserver classify_dist error after reconnect: %s", exc)
        return None, {}

    # ── cleanup ───────────────────────────────────────────────────────────────

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass
        try:
            self._proc.terminate()
            self._proc.wait(timeout=5)
        except Exception:
            pass
        try:
            _live_procs.remove(self._proc)
        except ValueError:
            pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class OlifantDraftModel:
    """Olifant memory-based LM draft model.

    Supports two loading modes:

    1. HuggingFace repo (default) — loads antalvdb/olifant-hf or any compatible
       HF repo with custom code via AutoModelForCausalLM + trust_remote_code=True.

    2. Local trained model — pass the directory produced by scripts/train_olifant.py.
       That directory must contain:
         - olifant_config.json  (written by the training script)
         - <name>.ibase         (TiMBL instance base)
       A persistent timblserver process is started once; all draft() calls reuse
       the same connection (no reload overhead after the first ~90 s startup).

    The tokenizer_name is used in mode 1; in mode 2 it is read from
    olifant_config.json and the argument is ignored.
    """

    HF_MODEL_ID = "antalvdb/olifant-hf"

    def __init__(
        self,
        model_name: str = HF_MODEL_ID,
        tokenizer_name: str = "mistralai/Mistral-7B-v0.1",
        with_distributions: bool = False,
    ) -> None:
        # When True, the timblserver runs with +D +vdb and predict_dist()
        # becomes available. Requires an ibase built with stored
        # distributions (the non-nodist model variants).
        self._with_distributions = with_distributions
        model_path = Path(model_name)
        config_path = model_path / "olifant_config.json" if model_path.is_dir() else None

        if config_path and config_path.exists():
            self._load_local(model_path, config_path)
        else:
            self._load_hf(model_name, tokenizer_name)

    # ── loaders ──────────────────────────────────────────────────────────────

    def _load_local(self, model_dir: Path, config_path: Path) -> None:
        config = json.loads(config_path.read_text())
        ibase = model_dir / config["ibase"]
        if not ibase.exists():
            raise FileNotFoundError(f"ibase not found: {ibase}")

        timblserver_bin = shutil.which("timblserver")
        if timblserver_bin is None:
            raise RuntimeError(
                "timblserver not found on PATH. Install with: brew install timblserver"
            )

        self._mode = "local"
        self._window_size: int = config.get("window_size", 4)
        self._tokenizer = AutoTokenizer.from_pretrained(config["tokenizer"])
        self._hf_model = None
        self._timbl: _TiMBLServer | None = None
        # Deferred: server starts on first draft() call to avoid loading all
        # models simultaneously and causing memory pressure.
        self._timbl_ibase = ibase
        self._timbl_algorithm = config.get("algorithm", "a0")
        self._timbl_distribution = config.get("distribution", False)
        self._timblserver_bin = timblserver_bin

    def _load_hf(self, model_name: str, tokenizer_name: str) -> None:
        self._mode = "hf"
        self._tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        self._hf_model = AutoModelForCausalLM.from_pretrained(
            model_name, trust_remote_code=True
        )
        self._hf_model.eval()

    # ── protocol ─────────────────────────────────────────────────────────────

    @property
    def name(self) -> str:
        return "olifant"

    def draft(self, prompt: str, n_tokens: int) -> list[DraftToken]:
        if self._mode == "local":
            return self._draft_local(prompt, n_tokens)
        return self._draft_hf(prompt, n_tokens)

    # ── local TiMBL inference ─────────────────────────────────────────────────

    def close(self) -> None:
        """Shut down the timblserver process and release the connection."""
        if self._mode == "local" and self._timbl is not None:
            self._timbl.close()
            self._timbl = None

    @property
    def tokenizer(self):
        """The SentencePiece tokenizer this model predicts in."""
        return self._tokenizer

    def predict_dist(self, context_tokens: list[str]) -> tuple[str | None, dict[str, float]]:
        """Predict the next token with its normalised class distribution.

        Only meaningful when constructed with with_distributions=True on an
        ibase that stores distributions; otherwise the distribution is empty.
        """
        if self._mode != "local":
            raise NotImplementedError("predict_dist() is only available in local TiMBL mode.")
        if self._timbl is None:
            self._timbl = _TiMBLServer(
                self._timblserver_bin, self._timbl_ibase, self._timbl_algorithm,
                distribution=self._timbl_distribution,
                verbose_dist=self._with_distributions,
            )
        window = context_tokens[-self._window_size:]
        if len(window) < self._window_size:
            window = ["_"] * (self._window_size - len(window)) + window
        return self._timbl.classify_dist(window)

    def predict_next(self, context_tokens: list[str]) -> str | None:
        """Predict the single next token (piece string) from token-string context.

        Pads short contexts, starts the timblserver lazily. Local (TiMBL) mode
        only. Used by HybridDraftModel to compose IGTree with a session memory.
        """
        if self._mode != "local":
            raise NotImplementedError("predict_next() is only available in local TiMBL mode.")
        if self._timbl is None:
            self._timbl = _TiMBLServer(
                self._timblserver_bin, self._timbl_ibase, self._timbl_algorithm,
                distribution=self._timbl_distribution,
                verbose_dist=self._with_distributions,
            )
        window = context_tokens[-self._window_size:]
        if len(window) < self._window_size:
            window = ["_"] * (self._window_size - len(window)) + window
        return self._timbl.classify(window)

    def draft_ids(self, context_ids: list[int], k: int) -> list[int]:
        """Return up to k draft token IDs for use with TrueSpeculativeDecoder.

        Operates entirely in token space: converts context IDs to token strings,
        queries timblserver, and returns the predicted token IDs directly without
        any text round-trip.  Only available in local (TiMBL) mode.
        """
        if self._mode != "local":
            raise NotImplementedError("draft_ids() is only available in local TiMBL mode.")
        if self._timbl is None:
            self._timbl = _TiMBLServer(
                self._timblserver_bin, self._timbl_ibase, self._timbl_algorithm,
                distribution=self._timbl_distribution,
                verbose_dist=self._with_distributions,
            )
        context_tokens: list[str] = self._tokenizer.convert_ids_to_tokens(context_ids)
        predicted_ids: list[int] = []

        for _ in range(k):
            window = context_tokens[-self._window_size:]
            if len(window) < self._window_size:
                window = ["_"] * (self._window_size - len(window)) + window

            predicted = self._timbl.classify(window)
            if predicted is None:
                break

            token_id = self._tokenizer.convert_tokens_to_ids(predicted)
            if token_id == self._tokenizer.unk_token_id:
                break
            predicted_ids.append(token_id)
            context_tokens.append(predicted)

        return predicted_ids

    def _draft_local(self, prompt: str, n_tokens: int) -> list[DraftToken]:
        """Query the persistent timblserver to generate n_tokens draft tokens."""
        if self._timbl is None:
            self._timbl = _TiMBLServer(
                self._timblserver_bin, self._timbl_ibase, self._timbl_algorithm,
                distribution=self._timbl_distribution,
                verbose_dist=self._with_distributions,
            )
        context_tokens: list[str] = self._tokenizer.tokenize(prompt)
        draft_tokens: list[DraftToken] = []

        for _ in range(n_tokens):
            window = context_tokens[-self._window_size:]
            if len(window) < self._window_size:
                window = ["_"] * (self._window_size - len(window)) + window

            predicted = self._timbl.classify(window)
            if predicted is None:
                break

            # SentencePiece uses ▁ (U+2581) as a word-boundary marker.
            # tokenizer.decode() on a single token strips the leading ▁ instead
            # of converting it to a space, causing false LCP mismatches.
            # Replacing ▁ → ' ' directly gives the correct surface form.
            text = predicted.replace("\u2581", " ")
            draft_tokens.append(DraftToken(text=text, logprob=0.0))
            context_tokens.append(predicted)

        return draft_tokens

    # ── HuggingFace inference ─────────────────────────────────────────────────

    def _draft_hf(self, prompt: str, n_tokens: int) -> list[DraftToken]:
        inputs = self._tokenizer(prompt, return_tensors="pt")
        n_prompt = inputs["input_ids"].shape[1]

        try:
            with torch.no_grad():
                output = self._hf_model.generate(
                    **inputs,
                    max_new_tokens=n_tokens,
                    do_sample=False,
                    output_scores=True,
                    return_dict_in_generate=True,
                )
            scores = output.scores
        except (TypeError, AttributeError):
            with torch.no_grad():
                output = self._hf_model.generate(
                    **inputs,
                    max_new_tokens=n_tokens,
                    do_sample=False,
                )
            scores = None

        sequences = getattr(output, "sequences", output)
        generated_ids = sequences[0, n_prompt:]

        draft_tokens: list[DraftToken] = []
        for i, token_id in enumerate(generated_ids):
            text = self._tokenizer.decode([token_id.item()])
            if scores is not None and i < len(scores):
                logprob = float(
                    torch.log_softmax(scores[i][0], dim=-1)[token_id].item()
                )
            else:
                logprob = 0.0
            draft_tokens.append(DraftToken(text=text, logprob=logprob))

        return draft_tokens
