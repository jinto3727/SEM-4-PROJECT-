"""Gemini text generation through the official ``google-genai`` SDK.

Responsibilities:
* never touch the API before an API key exists,
* translate SDK failures into typed, user-safe errors,
* keep the key out of every message and log line,
* retry once on rate limits and transient server errors.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass

from .config import Settings, get_settings
from .errors import (
    AuthError,
    LLMError,
    MissingAPIKeyError,
    ModelNotFoundError,
    RateLimitError,
    TransientLLMError,
)

_STATUS_PATTERN = re.compile(r"\b(400|401|403|404|429|500|502|503|504)\b")
_MAX_MESSAGE_CHARS = 300


@dataclass(frozen=True)
class LLMResponse:
    """Normalised generation result, independent of SDK response classes."""

    text: str
    model: str
    prompt_tokens: int = 0
    output_tokens: int = 0
    finish_reason: str = ""


class GeminiClient:
    """Small wrapper around ``client.models.generate_content``."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
        settings: Settings | None = None,
        runtime_client=None,
        max_retries: int = 1,
        retry_delay: float = 2.0,
    ) -> None:
        settings = settings or get_settings()
        self._api_key = api_key if api_key is not None else settings.gemini_api_key
        self.model = model or settings.gemini_model
        self.temperature = (
            settings.temperature if temperature is None else temperature
        )
        self.max_output_tokens = max_output_tokens or settings.max_output_tokens
        self._settings = settings
        self._runtime_client = runtime_client  # injectable for tests
        self._max_retries = max(0, max_retries)
        self._retry_delay = max(0.0, retry_delay)

    # -- state -----------------------------------------------------------
    @property
    def is_configured(self) -> bool:
        return len(self._api_key or "") > 10

    def _require_key(self) -> str:
        if not self.is_configured:
            raise MissingAPIKeyError()
        return self._api_key

    def _ensure_runtime(self):
        if self._runtime_client is not None:
            return self._runtime_client
        api_key = self._require_key()
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover - dependency issue
            raise LLMError(
                "google-genai is not installed. Run: pip install -r requirements.txt"
            ) from exc
        self._runtime_client = genai.Client(api_key=api_key)
        return self._runtime_client

    # -- generation ------------------------------------------------------
    def generate(
        self,
        prompt: str,
        system_instruction: str | None = None,
        temperature: float | None = None,
        max_output_tokens: int | None = None,
    ) -> LLMResponse:
        """Generate text once (with a single retry for transient failures)."""
        if not prompt or not prompt.strip():
            raise LLMError("The prompt is empty, so no request was sent.")

        client = self._ensure_runtime()
        config = self._build_config(system_instruction, temperature, max_output_tokens)
        attempts = 0

        while True:
            try:
                response = client.models.generate_content(
                    model=self.model,
                    contents=prompt,
                    config=config,
                )
            except Exception as exc:  # noqa: BLE001 - SDK raises several types
                error = self._translate(exc)
                retryable = isinstance(error, (RateLimitError, TransientLLMError))
                if retryable and attempts < self._max_retries:
                    attempts += 1
                    time.sleep(self._retry_delay * attempts)
                    continue
                raise error from exc
            return self._normalise(response)

    def _build_config(self, system_instruction, temperature, max_output_tokens):
        try:
            from google.genai import types
        except ImportError:  # pragma: no cover - tests inject a runtime client
            return None
        return types.GenerateContentConfig(
            system_instruction=system_instruction or None,
            temperature=self.temperature if temperature is None else temperature,
            max_output_tokens=(
                self.max_output_tokens if max_output_tokens is None else max_output_tokens
            ),
        )

    def _normalise(self, response) -> LLMResponse:
        text = (getattr(response, "text", "") or "").strip()

        finish_reason = ""
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            reason = getattr(candidates[0], "finish_reason", None)
            finish_reason = getattr(reason, "name", None) or str(reason or "")

        usage = getattr(response, "usage_metadata", None)
        prompt_tokens = int(getattr(usage, "prompt_token_count", 0) or 0) if usage else 0
        output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0) if usage else 0

        if not text:
            raise LLMError(
                "Gemini returned an empty answer"
                + (f" (finish reason: {finish_reason})" if finish_reason else "")
                + ". Try rephrasing the question."
            )

        return LLMResponse(
            text=text,
            model=self.model,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            finish_reason=finish_reason,
        )

    # -- error handling --------------------------------------------------
    def _sanitise(self, message: str) -> str:
        text = " ".join((message or "").split())
        if self._api_key:
            text = text.replace(self._api_key, "***")
        text = re.sub(r"AIza[0-9A-Za-z_\-]{10,}", "***", text)
        if len(text) > _MAX_MESSAGE_CHARS:
            text = text[:_MAX_MESSAGE_CHARS].rstrip() + "..."
        return text

    def _translate(self, exc: Exception) -> LLMError:
        """Map an SDK exception to a typed error with an actionable message."""
        raw = self._sanitise(str(exc))
        code = getattr(exc, "code", None)
        if isinstance(code, str) and code.isdigit():
            code = int(code)
        if not isinstance(code, int):
            match = _STATUS_PATTERN.search(raw)
            code = int(match.group(1)) if match else None

        status = str(getattr(exc, "status", "") or "").upper()
        lowered = raw.lower()

        if code == 429 or "resource_exhausted" in lowered or "rate limit" in lowered or "quota" in lowered:
            return RateLimitError(
                "The Gemini API rate limit or daily quota was reached. "
                "Wait about a minute and try again."
            )
        if code in (401, 403) or "permission_denied" in lowered or "unauthenticated" in lowered:
            return AuthError(
                "Gemini rejected the API key or the key lacks access to this model. "
                "Check GEMINI_API_KEY in your .env file."
            )
        if code == 404 or ("not found" in lowered and "model" in lowered):
            return ModelNotFoundError(
                f"The model '{self.model}' was not found for this API key. "
                "Set GEMINI_MODEL in .env to a model your key can use."
            )
        if code in (500, 502, 503, 504) or "unavailable" in lowered or "overloaded" in lowered:
            return TransientLLMError(
                "Gemini is temporarily unavailable. Please try again in a few seconds."
            )
        if code == 400 or "invalid_argument" in lowered:
            return LLMError(
                f"Gemini rejected the request: {raw or 'invalid argument'}."
            )
        return LLMError(f"The Gemini request failed: {raw or type(exc).__name__}.")

    # -- diagnostics -----------------------------------------------------
    def check_connection(self) -> str:
        """Cheap live check used by the sidebar's 'Test connection' button."""
        response = self.generate(
            "Reply with the single word: ready",
            temperature=0.0,
            max_output_tokens=16,
        )
        return response.text

    def list_models(self, limit: int = 40) -> list[str]:
        """Names of models visible to this key, useful when GEMINI_MODEL is wrong."""
        client = self._ensure_runtime()
        names: list[str] = []
        try:
            for model in client.models.list():
                name = getattr(model, "name", "") or ""
                names.append(name.replace("models/", ""))
                if len(names) >= limit:
                    break
        except Exception as exc:  # noqa: BLE001
            raise self._translate(exc) from exc
        return names
