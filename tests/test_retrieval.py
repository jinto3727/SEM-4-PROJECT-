"""Retrieval: thresholds, labelling and prompt context construction."""

from __future__ import annotations

import pytest

from core.errors import RetrievalError
from core.retrieval import Retriever


def _retriever(embedder, store, top_k=3, min_similarity=0.0) -> Retriever:
    return Retriever(embedder=embedder, store=store, top_k=top_k, min_similarity=min_similarity)


def test_retriever_returns_the_most_relevant_passage_first(seeded_store, embedder):
    passages = _retriever(embedder, seeded_store).retrieve("neural network methodology")
    assert passages
    assert passages[0].doc_name == "ai-report.pdf"
    assert passages[0].page_number in {1, 4}
    assert "neural network" in passages[0].text.lower()


def test_passages_are_labelled_sequentially(seeded_store, embedder):
    passages = _retriever(embedder, seeded_store).retrieve("neural network methodology", top_k=3)
    assert passages
    assert [passage.label for passage in passages] == [
        f"S{index}" for index in range(1, len(passages) + 1)
    ]
    assert len({passage.label for passage in passages}) == len(passages)


def test_minimum_similarity_filters_everything(seeded_store, embedder):
    passages = _retriever(embedder, seeded_store, min_similarity=1.0).retrieve("neural networks")
    assert passages == []


def test_document_filter_is_applied(seeded_store, embedder):
    passages = _retriever(embedder, seeded_store).retrieve(
        "revenue and profit", doc_ids=["docB"]
    )
    assert passages
    assert all(passage.doc_id == "docB" for passage in passages)


def test_context_contains_file_name_and_original_page(seeded_store, embedder):
    passages = _retriever(embedder, seeded_store).retrieve("neural network methodology")
    context = Retriever.build_context(passages)
    first = passages[0]
    assert (
        f"[{first.label}] File: {first.doc_name} | Page: {first.page_number}" in context
    )
    assert all(passage.doc_name in context for passage in passages)


def test_empty_question_raises(seeded_store, embedder):
    with pytest.raises(RetrievalError):
        _retriever(embedder, seeded_store).retrieve("  ")


def test_document_passages_support_label_offsets(seeded_store, embedder):
    retriever = _retriever(embedder, seeded_store)
    first = retriever.document_passages(["docA"], label_offset=0)
    second = retriever.document_passages(["docB"], label_offset=len(first))
    assert [p.label for p in first] == ["S1", "S2"]
    assert [p.label for p in second] == ["S3"]


def test_document_passages_ignore_empty_document(seeded_store, embedder):
    assert _retriever(embedder, seeded_store).document_passages(["nope"]) == []
