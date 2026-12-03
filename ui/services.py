"""Wiring of the core modules into a single, cached service bundle.

Streamlit re-runs the script on every interaction, so the embedder, the vector
store and the model client must live outside the script run. ``st.cache_resource``
provides that lifetime.
"""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from core.config import Settings, load_settings
from core.embeddings import Embedder
from core.gemini_client import GeminiClient
from core.ingestion import IngestionService
from core.rag import RAGPipeline
from core.retrieval import Retriever
from core.vector_store import VectorStore


@dataclass
class Services:
    """Everything the pages need, built once per session."""

    settings: Settings
    embedder: Embedder
    store: VectorStore
    llm: GeminiClient
    retriever: Retriever
    pipeline: RAGPipeline
    ingestion: IngestionService


@st.cache_resource(show_spinner=False)
def build_services() -> Services:
    """Create the long-lived service objects (embedder and DB load lazily)."""
    settings = load_settings()
    embedder = Embedder()
    store = VectorStore(settings.chroma_dir, settings.collection_name)
    llm = GeminiClient(settings=settings)
    retriever = Retriever(embedder=embedder, store=store)
    pipeline = RAGPipeline(retriever=retriever, llm=llm)
    ingestion = IngestionService(embedder=embedder, store=store, settings=settings)
    return Services(
        settings=settings,
        embedder=embedder,
        store=store,
        llm=llm,
        retriever=retriever,
        pipeline=pipeline,
        ingestion=ingestion,
    )


def get_services() -> Services:
    return build_services()


def reload_services() -> Services:
    """Re-read .env and rebuild the service bundle (sidebar action)."""
    build_services.clear()
    load_settings(refresh=True)
    return build_services()
