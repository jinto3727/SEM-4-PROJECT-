"""ChromaDB storage: insertion, similarity search, filters and deletion."""

from __future__ import annotations

from core.vector_store import VectorStore


def test_chunks_are_stored(seeded_store: VectorStore, seeded_chunks):
    assert seeded_store.count() == len(seeded_chunks)


def test_similarity_search_returns_the_best_match(seeded_store, embedder):
    hits = seeded_store.query(
        embedder.embed_query("convolutional neural network methodology"),
        top_k=2,
    )
    assert hits, "expected at least one hit"
    assert hits[0].doc_name == "ai-report.pdf"
    assert hits[0].page_number == 4
    assert 0.0 <= hits[0].similarity <= 1.0
    assert hits[0].similarity >= hits[1].similarity


def test_query_can_be_restricted_to_documents(seeded_store, embedder):
    hits = seeded_store.query(embedder.embed_query("revenue profit margin"), top_k=3, doc_ids=["docB"])
    assert hits
    assert all(hit.doc_id == "docB" for hit in hits)


def test_chunk_metadata_is_returned_with_the_text(seeded_store, embedder):
    hit = seeded_store.query(embedder.embed_query("neural networks"), top_k=1)[0]
    assert hit.doc_id == "docA"
    assert hit.chunk_id.startswith("docA-p")
    assert "neural network" in hit.text.lower()


def test_document_exists_detects_indexed_content(seeded_store: VectorStore):
    assert seeded_store.document_exists("docA") is True
    assert seeded_store.document_exists("missing-doc") is False


def test_adding_the_same_chunks_twice_stores_nothing_new(seeded_store, embedder, seeded_chunks):
    added = seeded_store.add_chunks(
        seeded_chunks,
        embedder.embed_documents([chunk.text for chunk in seeded_chunks]),
    )
    assert added == 0
    assert seeded_store.count() == len(seeded_chunks)


def test_delete_removes_only_that_document(seeded_store: VectorStore):
    removed = seeded_store.delete_document("docA")
    assert removed == 2
    assert seeded_store.document_exists("docA") is False
    assert seeded_store.document_exists("docB") is True
    assert seeded_store.count() == 1


def test_list_documents_aggregates_pages_and_chunks(seeded_store: VectorStore):
    documents = {doc.doc_id: doc for doc in seeded_store.list_documents()}
    assert set(documents) == {"docA", "docB"}
    assert documents["docA"].chunk_count == 2
    assert documents["docA"].page_count == 4
    assert documents["docA"].indexed_at == "2026-01-01 00:00 UTC"
    assert documents["docB"].page_count == 4


def test_get_chunks_is_ordered_by_page(seeded_store: VectorStore):
    chunks = seeded_store.get_chunks(["docA"])
    assert [chunk.page_number for chunk in chunks] == [1, 4]


def test_empty_store_returns_no_hits(store: VectorStore, embedder):
    assert store.count() == 0
    assert store.query(embedder.embed_query("anything"), top_k=3) == []
    assert store.list_documents() == []


def test_reset_clears_the_collection(seeded_store: VectorStore):
    seeded_store.reset()
    assert seeded_store.count() == 0
    assert seeded_store.list_documents() == []
