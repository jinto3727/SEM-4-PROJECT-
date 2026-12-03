"""Retrieval: turn a question into labelled, citable passages.

The retriever owns the similarity threshold and the ``[S1] / [S2]`` labelling
that the prompt and the citation checker share, so a label can never point at
a passage that was not actually sent to the model.
"""

from __future__ import annotations

from dataclasses import dataclass

from .config import get_settings
from .errors import RetrievalError
from .vector_store import ChunkRecord, VectorStore

MIN_QUESTION_CHARS = 2


@dataclass(frozen=True)
class RetrievedPassage:
    """A passage selected for the prompt, with its stable source label."""

    label: str
    text: str
    doc_id: str
    doc_name: str
    page_number: int
    chunk_index: int
    similarity: float


def _normalise(text: str) -> str:
    return " ".join(text.lower().split())


class Retriever:
    """Embeds a question and returns the most relevant stored chunks."""

    def __init__(
        self,
        embedder,
        store: VectorStore,
        top_k: int | None = None,
        min_similarity: float | None = None,
    ) -> None:
        settings = get_settings()
        self.embedder = embedder
        self.store = store
        self.top_k = top_k if top_k is not None else settings.top_k
        self.min_similarity = (
            min_similarity if min_similarity is not None else settings.min_similarity
        )

    def retrieve(
        self,
        question: str,
        top_k: int | None = None,
        doc_ids: list[str] | None = None,
        min_similarity: float | None = None,
    ) -> list[RetrievedPassage]:
        """Return relevant passages labelled ``S1..Sn``, best match first."""
        query = (question or "").strip()
        if len(query) < MIN_QUESTION_CHARS:
            raise RetrievalError("Please enter a question with at least two characters.")

        limit = top_k if top_k is not None else self.top_k
        threshold = min_similarity if min_similarity is not None else self.min_similarity

        embedding = self.embedder.embed_query(query)
        records: list[ChunkRecord] = self.store.query(embedding, top_k=limit, doc_ids=doc_ids)

        passages: list[RetrievedPassage] = []
        seen: set[str] = set()
        for record in records:
            if record.similarity < threshold:
                continue
            fingerprint = _normalise(record.text)
            if not fingerprint or fingerprint in seen:
                continue
            seen.add(fingerprint)
            passages.append(
                RetrievedPassage(
                    label=f"S{len(passages) + 1}",
                    text=record.text,
                    doc_id=record.doc_id,
                    doc_name=record.doc_name,
                    page_number=record.page_number,
                    chunk_index=record.chunk_index,
                    similarity=record.similarity,
                )
            )
        return passages

    def document_passages(
        self,
        doc_ids: list[str],
        max_chars: int = 12000,
        max_passages: int = 40,
        label_offset: int = 0,
    ) -> list[RetrievedPassage]:
        """Fetch chunks of specific documents, sampled evenly across the pages.

        Used by summarisation and comparison, where similarity ranking is not
        meaningful because the whole document is the subject.
        """
        records = self.store.get_chunks(doc_ids)
        if not records:
            return []

        if len(records) > max_passages:
            step = len(records) / max_passages
            records = [records[int(index * step)] for index in range(max_passages)]

        passages: list[RetrievedPassage] = []
        used = 0
        for record in records:
            if used >= max_chars:
                break
            remaining = max_chars - used
            text = record.text if len(record.text) <= remaining else record.text[:remaining]
            if len(text) < 40:
                break
            passages.append(
                RetrievedPassage(
                    label=f"S{label_offset + len(passages) + 1}",
                    text=text,
                    doc_id=record.doc_id,
                    doc_name=record.doc_name,
                    page_number=record.page_number,
                    chunk_index=record.chunk_index,
                    similarity=1.0,
                )
            )
            used += len(text)
        return passages

    @staticmethod
    def build_context(passages: list[RetrievedPassage], max_chars: int = 14000) -> str:
        """Render passages as a labelled context block for the prompt."""
        blocks: list[str] = []
        used = 0
        for passage in passages:
            header = (
                f"[{passage.label}] File: {passage.doc_name} | Page: {passage.page_number}"
            )
            body = passage.text.strip()
            block = f"{header}\n{body}"
            if used + len(block) > max_chars and blocks:
                break
            blocks.append(block)
            used += len(block) + 2
        return "\n\n".join(blocks)


def build_retriever(embedder, store: VectorStore) -> Retriever:
    """Factory kept for symmetry with the other modules."""
    return Retriever(embedder=embedder, store=store)
