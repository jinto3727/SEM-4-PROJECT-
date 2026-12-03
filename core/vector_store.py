"""ChromaDB persistence layer.

Wraps a single persistent collection and exposes the small surface the rest of
Knowly AI needs: add chunks, similarity search, document filters, listing and
deletion. ChromaDB is imported lazily so importing this module stays cheap.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .chunker import TextChunk
from .errors import VectorStoreError

_ADD_BATCH = 256


@dataclass(frozen=True)
class ChunkRecord:
    """A stored chunk returned by a query or a document fetch."""

    chunk_id: str
    text: str
    doc_id: str
    doc_name: str
    page_number: int
    chunk_index: int
    similarity: float = 1.0


@dataclass(frozen=True)
class DocumentRecord:
    """Aggregated view of one indexed document."""

    doc_id: str
    doc_name: str
    page_count: int
    chunk_count: int
    indexed_at: str


def _as_primitive(value: Any) -> str | int | float | bool:
    if isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


class VectorStore:
    """Persistent ChromaDB collection of document chunks."""

    def __init__(
        self,
        persist_dir: str | Path,
        collection_name: str = "knowly_chunks",
    ) -> None:
        self._persist_dir = Path(persist_dir)
        self._collection_name = collection_name
        self._client = None
        self._collection = None
        self._space = "cosine"
        self._lock = threading.Lock()

    # -- lifecycle -------------------------------------------------------
    @property
    def location(self) -> Path:
        return self._persist_dir

    @property
    def collection_name(self) -> str:
        return self._collection_name

    def _create_collection(self, client):
        """Create/open the collection with cosine space across Chroma versions."""
        try:
            return client.get_or_create_collection(
                name=self._collection_name,
                configuration={"hnsw": {"space": "cosine"}},
            )
        except Exception:  # noqa: BLE001 - older/newer signature differences
            try:
                return client.get_or_create_collection(
                    name=self._collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
            except Exception:  # noqa: BLE001
                return client.get_or_create_collection(name=self._collection_name)

    def _ensure_collection(self):
        if self._collection is not None:
            return self._collection

        with self._lock:
            if self._collection is not None:
                return self._collection
            try:
                import chromadb
                from chromadb.config import Settings as ChromaSettings
            except ImportError as exc:  # pragma: no cover - dependency issue
                raise VectorStoreError(
                    "chromadb is not installed. Run: pip install -r requirements.txt"
                ) from exc

            try:
                self._persist_dir.mkdir(parents=True, exist_ok=True)
                try:
                    client = chromadb.PersistentClient(
                        path=str(self._persist_dir),
                        settings=ChromaSettings(anonymized_telemetry=False),
                    )
                except TypeError:  # pragma: no cover - settings argument removed
                    client = chromadb.PersistentClient(path=str(self._persist_dir))
            except Exception as exc:  # noqa: BLE001
                raise VectorStoreError(
                    f"The vector database at '{self._persist_dir}' could not be opened."
                ) from exc

            collection = self._create_collection(client)
            self._client = client
            self._collection = collection
            self._space = self._detect_space(collection)
        return self._collection

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _detect_space(collection) -> str:
        """Read the real distance space so similarity mapping stays correct."""
        space = ""
        try:
            configuration = getattr(collection, "configuration", None)
            if isinstance(configuration, dict):
                hnsw = configuration.get("hnsw") or {}
                space = str(hnsw.get("space", "") or configuration.get("hnsw:space", ""))
        except Exception:  # noqa: BLE001 - attribute shape differs by version
            space = ""
        if not space:
            metadata = getattr(collection, "metadata", None) or {}
            space = str(metadata.get("hnsw:space", "") or "")
        return space.lower() or "cosine"

    def _distance_to_similarity(self, distance: float | None) -> float:
        if distance is None:
            return 0.0
        try:
            value = float(distance)
        except (TypeError, ValueError):
            return 0.0
        if self._space == "cosine":
            similarity = 1.0 - value
        elif self._space == "ip":
            similarity = 1.0 - value
        else:  # l2 / squared l2 on normalised vectors is monotonic in cosine
            similarity = 1.0 - min(value, 2.0) / 2.0
        return max(0.0, min(1.0, similarity))

    @staticmethod
    def _record_from(metadata: dict[str, Any] | None, chunk_id: str, text: str,
                     similarity: float) -> ChunkRecord:
        meta = metadata or {}
        return ChunkRecord(
            chunk_id=chunk_id,
            text=text or "",
            doc_id=str(meta.get("doc_id", "")),
            doc_name=str(meta.get("doc_name", "Unknown document")),
            page_number=int(meta.get("page_number", 0) or 0),
            chunk_index=int(meta.get("chunk_index", 0) or 0),
            similarity=similarity,
        )

    def _existing_ids(self, ids: Sequence[str]) -> set[str]:
        collection = self._ensure_collection()
        found: set[str] = set()
        for start in range(0, len(ids), _ADD_BATCH):
            batch = list(ids[start : start + _ADD_BATCH])
            try:
                result = collection.get(ids=batch, include=["metadatas"])
            except Exception:  # noqa: BLE001 - never block ingestion on this probe
                return found
            found.update(result.get("ids") or [])
        return found

    # -- writes ----------------------------------------------------------
    def add_chunks(
        self,
        chunks: Sequence[TextChunk],
        embeddings: Sequence[Sequence[float]],
        extra_metadata: dict[str, Any] | None = None,
    ) -> int:
        """Insert chunks with their vectors; existing ids are skipped."""
        if len(chunks) != len(embeddings):
            raise VectorStoreError(
                "Chunk and embedding counts differ, so nothing was stored."
            )
        if not chunks:
            return 0

        collection = self._ensure_collection()
        existing = self._existing_ids([chunk.chunk_id for chunk in chunks])
        extra = {key: _as_primitive(value) for key, value in (extra_metadata or {}).items()}

        added = 0
        try:
            for start in range(0, len(chunks), _ADD_BATCH):
                batch = [
                    (chunk, vector)
                    for chunk, vector in zip(
                        chunks[start : start + _ADD_BATCH],
                        embeddings[start : start + _ADD_BATCH],
                    )
                    if chunk.chunk_id not in existing
                ]
                if not batch:
                    continue
                collection.add(
                    ids=[chunk.chunk_id for chunk, _ in batch],
                    embeddings=[list(vector) for _, vector in batch],
                    documents=[chunk.text for chunk, _ in batch],
                    metadatas=[
                        {
                            "doc_id": chunk.doc_id,
                            "doc_name": chunk.doc_name,
                            "page_number": chunk.page_number,
                            "chunk_index": chunk.chunk_index,
                            "page_chunk_index": chunk.page_chunk_index,
                            "char_count": chunk.char_count,
                            **extra,
                        }
                        for chunk, _ in batch
                    ],
                )
                added += len(batch)
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError(
                "The chunks could not be written to ChromaDB. "
                "Close other running copies of the app and try again."
            ) from exc
        return added

    def delete_document(self, doc_id: str) -> int:
        """Remove every chunk of one document; returns chunks removed."""
        if not doc_id:
            return 0
        collection = self._ensure_collection()
        before = self.count()
        try:
            collection.delete(where={"doc_id": doc_id})
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError("The document could not be removed.") from exc
        return max(0, before - self.count())

    def reset(self) -> None:
        """Delete the whole collection (used by 'Clear all documents')."""
        collection = self._ensure_collection()
        try:
            self._client.delete_collection(name=self._collection_name)  # type: ignore[union-attr]
            self._collection = self._create_collection(self._client)  # type: ignore[arg-type]
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError("The vector database could not be cleared.") from exc
        finally:
            del collection  # only kept to guarantee initialisation happened

    # -- reads -----------------------------------------------------------
    def count(self) -> int:
        collection = self._ensure_collection()
        try:
            return int(collection.count())
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError("The vector database could not be read.") from exc

    def query(
        self,
        query_embedding: Sequence[float],
        top_k: int = 5,
        doc_ids: Iterable[str] | None = None,
    ) -> list[ChunkRecord]:
        """Cosine similarity search, optionally restricted to some documents."""
        if not query_embedding:
            raise VectorStoreError("An empty query vector cannot be searched.")
        collection = self._ensure_collection()
        total = self.count()
        if total == 0:
            return []

        where = None
        ids = [doc_id for doc_id in (doc_ids or []) if doc_id]
        if ids:
            where = {"doc_id": {"$in": ids}}

        n_results = max(1, min(int(top_k), total))
        try:
            response = collection.query(
                query_embeddings=[list(query_embedding)],
                n_results=n_results,
                where=where,
                include=["documents", "metadatas", "distances"],
            )
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError("The similarity search failed.") from exc

        documents = (response.get("documents") or [[]])[0]
        metadatas = (response.get("metadatas") or [[]])[0]
        distances = (response.get("distances") or [[]])[0]
        ids_out = (response.get("ids") or [[]])[0]

        records: list[ChunkRecord] = []
        for index, chunk_id in enumerate(ids_out):
            records.append(
                self._record_from(
                    metadatas[index] if index < len(metadatas) else None,
                    chunk_id,
                    documents[index] if index < len(documents) else "",
                    self._distance_to_similarity(
                        distances[index] if index < len(distances) else None
                    ),
                )
            )
        return records

    def get_chunks(
        self,
        doc_ids: Sequence[str],
        limit: int | None = None,
    ) -> list[ChunkRecord]:
        """Fetch stored chunks for documents, ordered by page then position."""
        ids = [doc_id for doc_id in doc_ids if doc_id]
        if not ids:
            return []
        collection = self._ensure_collection()
        try:
            response = collection.get(
                where={"doc_id": {"$in": ids}},
                include=["documents", "metadatas"],
                limit=limit,
            )
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError("Stored document chunks could not be read.") from exc

        documents = response.get("documents") or []
        metadatas = response.get("metadatas") or []
        records = [
            self._record_from(
                metadatas[index] if index < len(metadatas) else None,
                chunk_id,
                documents[index] if index < len(documents) else "",
                1.0,
            )
            for index, chunk_id in enumerate(response.get("ids") or [])
        ]
        records.sort(key=lambda item: (item.doc_name.lower(), item.page_number, item.chunk_index))
        return records

    def document_exists(self, doc_id: str) -> bool:
        if not doc_id:
            return False
        collection = self._ensure_collection()
        try:
            response = collection.get(
                where={"doc_id": doc_id}, include=["metadatas"], limit=1
            )
        except Exception:  # noqa: BLE001 - treat probe failure as "unknown"
            return False
        return bool(response.get("ids"))

    def list_documents(self) -> list[DocumentRecord]:
        """Aggregate stored chunk metadata into one row per document."""
        collection = self._ensure_collection()
        if self.count() == 0:
            return []
        try:
            response = collection.get(include=["metadatas"])
        except Exception as exc:  # noqa: BLE001
            raise VectorStoreError("The document list could not be read.") from exc

        grouped: dict[str, dict[str, Any]] = {}
        for meta in response.get("metadatas") or []:
            if not meta:
                continue
            doc_id = str(meta.get("doc_id", ""))
            if not doc_id:
                continue
            entry = grouped.setdefault(
                doc_id,
                {
                    "doc_name": str(meta.get("doc_name", "Unknown document")),
                    "page_number": int(meta.get("page_number", 0) or 0),
                    "doc_page_count": int(meta.get("doc_page_count", 0) or 0),
                    "indexed_at": str(meta.get("indexed_at", "")),
                    "chunks": 0,
                },
            )
            entry["chunks"] += 1
            entry["page_number"] = max(entry["page_number"], int(meta.get("page_number", 0) or 0))
            entry["doc_page_count"] = max(
                entry["doc_page_count"], int(meta.get("doc_page_count", 0) or 0)
            )

        records = [
            DocumentRecord(
                doc_id=doc_id,
                doc_name=data["doc_name"],
                page_count=int(data["doc_page_count"] or data["page_number"]),
                chunk_count=int(data["chunks"]),
                indexed_at=str(data["indexed_at"]),
            )
            for doc_id, data in grouped.items()
        ]
        records.sort(key=lambda item: item.doc_name.lower())
        return records

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        for record in self.list_documents():
            if record.doc_id == doc_id:
                return record
        return None
