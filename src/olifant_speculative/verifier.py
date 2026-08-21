from __future__ import annotations

import json
from dataclasses import dataclass, field

import httpx


class OllamaConnectionError(RuntimeError):
    """Raised when OllamaVerifier cannot reach the Ollama server."""


@dataclass
class VerifierToken:
    text: str
    logprob: float | None = None


@dataclass
class VerifierOutput:
    tokens: list[VerifierToken]
    total_duration_ns: int = 0


class OllamaVerifier:
    """Wraps Ollama's streaming /api/generate endpoint.

    Uses temperature=0 (greedy) for reproducible speculative-decoding
    verification. Logprobs are collected when Ollama returns them but
    are not required for the greedy acceptance algorithm.
    """

    def __init__(
        self,
        model: str = "mistral",
        host: str = "http://localhost:11434",
    ) -> None:
        self.model = model
        self.host = host
        self._check_connection()

    # ── private ──────────────────────────────────────────────────────────────

    def _check_connection(self) -> None:
        try:
            httpx.get(f"{self.host}/api/tags", timeout=5.0).raise_for_status()
        except Exception as exc:
            raise OllamaConnectionError(
                f"Cannot connect to Ollama at {self.host}. "
                f"Is Ollama running? (`ollama serve`)  Error: {exc}"
            ) from exc

    # ── public ───────────────────────────────────────────────────────────────

    def generate(self, prompt: str, num_predict: int) -> VerifierOutput:
        """Stream *num_predict* tokens from Ollama (greedy, seed=42)."""
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": True,
            "options": {
                "num_predict": num_predict,
                "temperature": 0.0,
                "seed": 42,
            },
        }
        tokens: list[VerifierToken] = []
        total_duration = 0

        with httpx.Client(timeout=120.0) as client:
            with client.stream(
                "POST", f"{self.host}/api/generate", json=payload
            ) as resp:
                resp.raise_for_status()
                for line in resp.iter_lines():
                    line = line.strip()
                    if not line:
                        continue
                    data = json.loads(line)
                    if data.get("done"):
                        total_duration = data.get("total_duration", 0)
                    else:
                        tokens.append(
                            VerifierToken(
                                text=data.get("response", ""),
                                logprob=data.get("logprob"),
                            )
                        )

        return VerifierOutput(tokens=tokens, total_duration_ns=total_duration)
