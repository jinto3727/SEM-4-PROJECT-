"""Sentence Transformers embedding generation.

The model is loaded lazily, so starting the app or running the test suite does
not download or initialise PyTorch until the first document is embedded.
Vectors are L2-normalised, which makes ChromaDB's cosine distance equivalent
to ``1 - cosine similarity``.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence

from .config import DEFAULT_EMBEDDING_MODEL, get_settings
from .errors import EmbeddingError


class Embedder:
    """Thin, lazily initialised wrapper around ``SentenceTransformer``."""

    def __init__(
        self,
        model_name: str | None = None,
        batch_size: int | None = None,
        device: str = "cpu",
    ) -> None:
        settings = get_settings()
        self._model_name = model_name or settings.embedding_model or DEFAULT_EMBEDDING_MODEL
        self._batch_size = batch_size or settings.embedding_batch_size
        self._device = device
        self._model = None
        self._lock = threading.Lock()

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def _load(self):
        if self._model is not None:
            return self._model
        with self._lock:
            if self._model is not None:
                return self._model
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:  # pragma: no cover - dependency issue
                raise EmbeddingError(
                    "sentence-transformers is not installed. Run: pip install -r requirements.txt"
                ) from exc
            try:
                self._model = SentenceTransformer(self._model_name, device=self._device)
            except Exception as exc:  # noqa: BLE001 - download/IO failures vary
                reason = " ".join(str(exc).split())[:200]
                raise EmbeddingError(
                    f"The embedding model '{self._model_name}' could not be loaded "
                    f"({type(exc).__name__}: {reason}). Check your internet connection "
                    "the first time it downloads."
                ) from exc
            return self._model

    def warm_up(self) -> None:
        """Pre-load the model (call behind a spinner in the UI)."""
        self._load()

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed many chunks in batches; returns plain lists for ChromaDB."""
        clean = [text for text in texts if text and text.strip()]
        if not clean:
            return []
        model = self._load()
        try:
            vectors = model.encode(
                clean,
                batch_size=self._batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )
        except Exception as exc:  # noqa: BLE001
            raise EmbeddingError("The document chunks could not be embedded.") from exc
        return [vector.tolist() for vector in vectors]

    def embed_query(self, text: str) -> list[float]:
        """Embed a single user question."""
        if not text or not text.strip():
            raise EmbeddingError("The question is empty, so it cannot be embedded.")
        vectors = self.embed_documents([text.strip()])
        return vectors[0]

    @property
    def dimension(self) -> int:
        """Vector size, resolved from the model without embedding anything."""
        model = self._load()
        try:  # sentence-transformers >= 5.7 renamed the method
            return int(model.get_embedding_dimension())
        except AttributeError:
            pass
        try:
            return int(model.get_sentence_embedding_dimension())
        except Exception:  # noqa: BLE001
            return len(self.embed_query("dimension probe"))


def _self_test() -> None:  # pragma: no cover - manual smoke check
    embedder = Embedder()
    print("model:", embedder.model_name, "dimension:", embedder.dimension)
    print("similarity check:", embedder.embed_query("hello")[:3])


if __name__ == "__main__":  # pragma: no cover
    _self_test()
