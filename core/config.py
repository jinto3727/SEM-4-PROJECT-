"""Configuration loading for Knowly AI.

Every tunable value is read from environment variables, optionally supplied by
a project-root ``.env`` file, so no secret or magic number lives in the source
code. ``get_settings()`` caches the parsed result for the process lifetime.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from .errors import ConfigurationError, MissingAPIKeyError

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "chroma_db"

# Load .env once. Real environment variables win over the file.
load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _env_str(name: str, default: str) -> str:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip()


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(float(raw.strip()))
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a whole number, got {raw!r}.") from exc
    if not minimum <= value <= maximum:
        raise ConfigurationError(
            f"{name} must be between {minimum} and {maximum}, got {value}."
        )
    return value


def _env_float(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ConfigurationError(f"{name} must be a number, got {raw!r}.") from exc
    if not minimum <= value <= maximum:
        raise ConfigurationError(
            f"{name} must be between {minimum} and {maximum}, got {value}."
        )
    return value


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    path = Path(raw.strip()).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


@dataclass(frozen=True)
class Settings:
    """Immutable snapshot of the application configuration."""

    gemini_api_key: str
    gemini_model: str
    embedding_model: str
    embedding_batch_size: int
    chunk_size: int
    chunk_overlap: int
    top_k: int
    min_similarity: float
    temperature: float
    max_output_tokens: int
    max_file_size_mb: int
    max_files_per_upload: int
    history_turns: int
    chroma_dir: Path
    collection_name: str

    def __post_init__(self) -> None:
        if self.chunk_overlap >= self.chunk_size:
            raise ConfigurationError(
                "CHUNK_OVERLAP must be smaller than CHUNK_SIZE "
                f"(overlap={self.chunk_overlap}, size={self.chunk_size})."
            )
        if not 0.0 <= self.min_similarity <= 1.0:
            raise ConfigurationError("MIN_SIMILARITY must be between 0.0 and 1.0.")
        if not self.gemini_model:
            raise ConfigurationError("GEMINI_MODEL must not be empty.")

    # -- secrets ---------------------------------------------------------
    @property
    def has_api_key(self) -> bool:
        """True when a plausible API key is configured (never logs the value)."""
        return len(self.gemini_api_key) > 10

    def require_api_key(self) -> str:
        """Return the key or raise a configuration error with setup guidance."""
        if not self.has_api_key:
            raise MissingAPIKeyError()
        return self.gemini_api_key

    # -- display ---------------------------------------------------------
    def public_summary(self) -> dict[str, object]:
        """Configuration safe to render in the UI (no secrets)."""
        return {
            "gemini_model": self.gemini_model,
            "embedding_model": self.embedding_model,
            "chunk_size": self.chunk_size,
            "chunk_overlap": self.chunk_overlap,
            "top_k": self.top_k,
            "min_similarity": self.min_similarity,
            "chroma_dir": str(self.chroma_dir),
            "api_configured": self.has_api_key,
        }


def load_settings(refresh: bool = False) -> Settings:
    """Build :class:`Settings` from the environment, caching by default."""
    global _SETTINGS
    if _SETTINGS is not None and not refresh:
        return _SETTINGS

    api_key = _env_str("GEMINI_API_KEY", "") or _env_str("GOOGLE_API_KEY", "")

    _SETTINGS = Settings(
        gemini_api_key=api_key,
        gemini_model=_env_str("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
        embedding_model=_env_str("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        embedding_batch_size=_env_int("EMBEDDING_BATCH_SIZE", 32, 1, 256),
        chunk_size=_env_int("CHUNK_SIZE", 1000, 200, 4000),
        chunk_overlap=_env_int("CHUNK_OVERLAP", 150, 0, 1000),
        top_k=_env_int("TOP_K", 5, 1, 20),
        min_similarity=_env_float("MIN_SIMILARITY", 0.2, 0.0, 1.0),
        temperature=_env_float("TEMPERATURE", 0.2, 0.0, 1.0),
        max_output_tokens=_env_int("MAX_OUTPUT_TOKENS", 1200, 64, 8192),
        max_file_size_mb=_env_int("MAX_FILE_SIZE_MB", 25, 1, 200),
        max_files_per_upload=_env_int("MAX_FILES_PER_UPLOAD", 10, 1, 50),
        history_turns=_env_int("HISTORY_TURNS", 3, 0, 10),
        chroma_dir=_env_path("CHROMA_DIR", DEFAULT_CHROMA_DIR),
        collection_name=_env_str("CHROMA_COLLECTION", "knowly_chunks"),
    )
    return _SETTINGS


_SETTINGS: Settings | None = None


def get_settings() -> Settings:
    """Cached accessor used by the application and by tests."""
    return load_settings()
