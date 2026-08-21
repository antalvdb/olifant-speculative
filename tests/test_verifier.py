import json
import pytest
from unittest.mock import MagicMock, patch
from olifant_speculative.verifier import (
    OllamaVerifier,
    OllamaConnectionError,
    VerifierToken,
    VerifierOutput,
)


# ── Unit tests (no Ollama needed) ────────────────────────────────────────────

def test_verifier_token_fields():
    tok = VerifierToken(text=" sky", logprob=-0.3)
    assert tok.text == " sky"
    assert tok.logprob == -0.3


def test_verifier_output_collects_tokens():
    tokens = [VerifierToken(" the", None), VerifierToken(" sky", None)]
    out = VerifierOutput(tokens=tokens, total_duration_ns=1000)
    assert len(out.tokens) == 2
    assert out.total_duration_ns == 1000


def test_connection_error_raised_when_ollama_unreachable():
    with patch("httpx.get", side_effect=Exception("refused")):
        with pytest.raises(OllamaConnectionError, match="localhost"):
            OllamaVerifier(model="mistral", host="http://localhost:11434")


def _make_stream_lines(*words):
    """Helper: produce fake Ollama streaming response lines."""
    lines = [json.dumps({"response": w, "done": False}) for w in words]
    lines.append(json.dumps({"response": "", "done": True, "total_duration": 999}))
    return lines


def test_generate_parses_streaming_tokens():
    lines = _make_stream_lines(" The", " sky", " is", " blue", " .")

    mock_response = MagicMock()
    mock_response.raise_for_status = MagicMock()
    mock_response.iter_lines.return_value = iter(lines)
    mock_response.__enter__ = lambda s: s
    mock_response.__exit__ = MagicMock(return_value=False)

    mock_client = MagicMock()
    mock_client.stream.return_value = mock_response
    mock_client.__enter__ = lambda s: s
    mock_client.__exit__ = MagicMock(return_value=False)

    with patch("olifant_speculative.verifier.httpx.get"):  # suppress connectivity check
        with patch("olifant_speculative.verifier.httpx.Client", return_value=mock_client):
            verifier = OllamaVerifier.__new__(OllamaVerifier)
            verifier.model = "mistral"
            verifier.host = "http://localhost:11434"
            out = verifier.generate("prompt", num_predict=5)

    assert len(out.tokens) == 5
    assert out.tokens[0].text == " The"
    assert out.tokens[3].text == " blue"
    assert out.total_duration_ns == 999


# ── Integration tests (require live Ollama) ──────────────────────────────────

@pytest.mark.integration
def test_live_generate_returns_tokens():
    verifier = OllamaVerifier(model="mistral")
    out = verifier.generate("The sky is", num_predict=3)
    assert len(out.tokens) == 3
    assert all(isinstance(t.text, str) for t in out.tokens)
