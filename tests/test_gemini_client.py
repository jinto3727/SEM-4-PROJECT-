"""Gemini client: key handling, error translation and response normalisation.

No network access is used: a fake runtime client stands in for ``genai.Client``.
"""

from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace

import pytest

from core.config import get_settings
from core.errors import (
    AuthError,
    LLMError,
    MissingAPIKeyError,
    ModelNotFoundError,
    RateLimitError,
    TransientLLMError,
)
from core.gemini_client import GeminiClient

TEST_KEY = "test-key-value-123456789"


def _settings_without_key():
    return replace(get_settings(), gemini_api_key="")


class _Models:
    def __init__(self, error: Exception | None = None, response=None):
        self.error = error
        self.response = response
        self.calls: list[dict] = []

    def generate_content(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.response


class _Runtime:
    def __init__(self, models: _Models):
        self.models = models


def _client(models: _Models, **kwargs) -> GeminiClient:
    settings = replace(get_settings(), gemini_api_key=TEST_KEY)
    return GeminiClient(
        settings=settings,
        runtime_client=_Runtime(models),
        max_retries=0,
        retry_delay=0.0,
        **kwargs,
    )


class _Response:
    def __init__(self, text: str, finish_reason: str = "STOP"):
        self.text = text
        self.candidates = [SimpleNamespace(finish_reason=finish_reason)]
        self.usage_metadata = SimpleNamespace(prompt_token_count=12, candidates_token_count=7)


def test_missing_api_key_fails_before_any_request():
    client = GeminiClient(settings=_settings_without_key())
    assert client.is_configured is False
    with pytest.raises(MissingAPIKeyError):
        client.generate("hello")


def test_key_is_never_considered_configured_when_short():
    client = GeminiClient(api_key="short")
    assert client.is_configured is False


def test_successful_generation_is_normalised():
    client = _client(_Models(response=_Response("Ready")))
    result = client.generate("Say ready")
    assert result.text == "Ready"
    assert result.model == client.model
    assert result.prompt_tokens == 12
    assert result.output_tokens == 7
    assert result.finish_reason == "STOP"


def test_rate_limit_is_translated():
    client = _client(_Models(error=RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")))
    with pytest.raises(RateLimitError):
        client.generate("hello")


def test_invalid_key_is_translated():
    client = _client(_Models(error=RuntimeError("403 PERMISSION_DENIED")))
    with pytest.raises(AuthError):
        client.generate("hello")


def test_unknown_model_is_translated():
    client = _client(_Models(error=RuntimeError("404 NOT_FOUND: models/ghost is not found")))
    with pytest.raises(ModelNotFoundError):
        client.generate("hello")


def test_server_error_is_transient():
    client = _client(_Models(error=RuntimeError("503 UNAVAILABLE: overloaded")))
    with pytest.raises(TransientLLMError):
        client.generate("hello")


def test_api_key_is_redacted_from_error_messages():
    leaky = RuntimeError(f"400 INVALID_ARGUMENT for key {TEST_KEY}")
    client = _client(_Models(error=leaky))
    with pytest.raises(LLMError) as info:
        client.generate("hello")
    message = str(info.value)
    assert TEST_KEY not in message
    assert "***" in message


def test_empty_prompt_is_rejected_without_a_request():
    models = _Models(response=_Response("unused"))
    client = _client(models)
    with pytest.raises(LLMError):
        client.generate("   ")
    assert models.calls == []


def test_empty_model_response_becomes_an_error():
    client = _client(_Models(response=_Response("", finish_reason="SAFETY")))
    with pytest.raises(LLMError, match="empty answer"):
        client.generate("hello")


def test_prompt_and_system_instruction_are_forwarded():
    models = _Models(response=_Response("ok"))
    client = _client(models)
    client.generate("question", system_instruction="be strict")
    assert models.calls[0]["model"] == client.model
    assert models.calls[0]["contents"] == "question"
