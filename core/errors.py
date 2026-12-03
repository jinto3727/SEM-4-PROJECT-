"""Exception types used across Knowly AI.

Every recoverable failure derives from :class:`KnowlyError`, so the interface
can catch a single base class and show ``user_message`` instead of a traceback.
Messages never contain API keys or other secrets.
"""

from __future__ import annotations


class KnowlyError(Exception):
    """Base class for expected, user-facing failures."""

    default_message = "Something went wrong inside Knowly AI."

    def __init__(self, message: str | None = None) -> None:
        text = (message or self.default_message).strip()
        super().__init__(text)
        self.user_message = text


class ConfigurationError(KnowlyError):
    """Invalid or missing configuration value."""

    default_message = "Knowly AI is not configured correctly."


class MissingAPIKeyError(ConfigurationError):
    """Raised when no Gemini API key is available."""

    default_message = (
        "No Gemini API key was found. Copy .env.example to .env, set "
        "GEMINI_API_KEY, then restart the app."
    )


class PDFProcessingError(KnowlyError):
    """Raised when an uploaded file cannot be parsed as a PDF."""

    default_message = "The PDF could not be processed."


class ChunkingError(KnowlyError):
    """Raised when extracted text cannot be split into usable chunks."""

    default_message = "The extracted text could not be split into chunks."


class EmbeddingError(KnowlyError):
    """Raised when vector generation fails."""

    default_message = "Text embeddings could not be generated."


class VectorStoreError(KnowlyError):
    """Raised when ChromaDB cannot complete an operation."""

    default_message = "The vector database could not complete the request."


class RetrievalError(KnowlyError):
    """Raised when a question cannot be turned into search results."""

    default_message = "Relevant passages could not be retrieved."


class LLMError(KnowlyError):
    """Base class for language-model failures."""

    default_message = "The language model request failed."


class RateLimitError(LLMError):
    """Quota or per-minute limit reached."""

    default_message = (
        "The Gemini API rate limit was reached. Wait about a minute, then try again."
    )


class TransientLLMError(LLMError):
    """A temporary server-side failure worth retrying once."""

    default_message = "Gemini returned a temporary server error. Please try again."


class AuthError(LLMError):
    """The API key was rejected."""

    default_message = "Gemini rejected the API key. Check GEMINI_API_KEY in your .env file."


class ModelNotFoundError(LLMError):
    """The configured model is not available to this key."""

    default_message = (
        "The configured Gemini model is not available to this API key. "
        "Set GEMINI_MODEL in .env to a model your key can use."
    )
