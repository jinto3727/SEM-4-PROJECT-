"""RAG pipeline: grounding, citation validation and multi-document tasks."""

from __future__ import annotations

import pytest

from core.errors import RetrievalError
from core.gemini_client import LLMResponse
from core.rag import NOT_FOUND_PHRASE, RAGPipeline
from core.retrieval import Retriever


class FakeLLM:
    """Deterministic stand-in for :class:`core.gemini_client.GeminiClient`."""

    def __init__(self, text: str, model: str = "fake-gemini"):
        self.text = text
        self.model = model
        self.calls: list[str] = []
        self.system_instructions: list[str] = []

    def generate(self, prompt, system_instruction=None, **kwargs) -> LLMResponse:
        self.calls.append(prompt)
        self.system_instructions.append(system_instruction or "")
        return LLMResponse(text=self.text, model=self.model)


def _pipeline(store, embedder, llm, top_k=3, min_similarity=0.0) -> RAGPipeline:
    retriever = Retriever(
        embedder=embedder, store=store, top_k=top_k, min_similarity=min_similarity
    )
    return RAGPipeline(retriever=retriever, llm=llm, top_k=top_k)


def test_answer_is_grounded_and_sources_match_the_prompt(seeded_store, embedder):
    llm = FakeLLM("Neural networks learn patterns from data [S1].")
    result = _pipeline(seeded_store, embedder, llm).answer("How do neural networks learn?")

    assert result.found is True
    assert "[S1]" in result.answer
    assert result.sources
    assert result.sources[0].page_number == 1
    assert result.sources[0].doc_name == "ai-report.pdf"
    assert "File: ai-report.pdf | Page: 1" in llm.calls[0]


def test_prompt_contains_strict_grounding_instructions(seeded_store, embedder):
    llm = FakeLLM("Answer [S1].")
    _pipeline(seeded_store, embedder, llm).answer("What is the methodology?")
    instruction = llm.system_instructions[0]
    assert "only" in instruction.lower()
    assert NOT_FOUND_PHRASE in instruction
    assert "never invent" in instruction.lower()


def test_invented_citations_are_removed(seeded_store, embedder):
    llm = FakeLLM("Neural networks learn patterns [S1] and also [S9].")
    result = _pipeline(seeded_store, embedder, llm).answer("How do neural networks learn?")

    assert "[S1]" in result.answer
    assert "[S9]" not in result.answer
    assert result.removed_citations == ("S9",)


def test_multiple_citations_are_split_and_validated(seeded_store, embedder):
    llm = FakeLLM("Both reports agree [S1, S3] but the detail is [S7].")
    result = _pipeline(seeded_store, embedder, llm).answer("What do the reports agree on?")

    assert "[S1][S2]" in result.answer or "[S1][S3]" in result.answer
    assert "[S7]" not in result.answer
    assert "S7" in result.removed_citations


def test_not_found_answer_is_flagged_as_unsupported(seeded_store, embedder):
    llm = FakeLLM(NOT_FOUND_PHRASE)
    result = _pipeline(seeded_store, embedder, llm).answer("What is the capital of France?")

    assert result.found is False
    assert result.answer == NOT_FOUND_PHRASE


def test_no_retrieved_passage_skips_the_model_entirely(seeded_store, embedder):
    llm = FakeLLM("This must never be used.")
    result = _pipeline(seeded_store, embedder, llm, min_similarity=1.0).answer(
        "What is the capital of France?"
    )

    assert result.answer == NOT_FOUND_PHRASE
    assert result.found is False
    assert result.sources == ()
    assert llm.calls == []


def test_empty_question_is_rejected(seeded_store, embedder):
    with pytest.raises(RetrievalError):
        _pipeline(seeded_store, embedder, FakeLLM("x")).answer("   ")


def test_history_is_included_in_the_prompt(seeded_store, embedder):
    llm = FakeLLM("It used a convolutional network [S2].")
    history = [
        {"role": "user", "content": "What methodology was used in the study?"},
        {"role": "assistant", "content": "The report describes a neural network [S2]."},
    ]
    _pipeline(seeded_store, embedder, llm).answer(
        "How accurate was it on the test set?", chat_history=history
    )
    assert "CONVERSATION SO FAR" in llm.calls[0]
    assert "What methodology was used" in llm.calls[0]


def test_short_follow_up_reuses_the_previous_question_for_search(seeded_store, embedder):
    pipeline = _pipeline(seeded_store, embedder, FakeLLM("x"))
    history = [{"role": "user", "content": "What methodology was used?"}]
    query = pipeline._search_query("And the accuracy?", history)
    assert "What methodology was used?" in query
    assert "And the accuracy?" in query


def test_document_filter_limits_sources_to_one_document(seeded_store, embedder):
    llm = FakeLLM("Revenue rose [S1].")
    result = _pipeline(seeded_store, embedder, llm).answer(
        "What happened to revenue?", doc_ids=["docB"]
    )
    assert {source.doc_id for source in result.sources} == {"docB"}


def test_summary_uses_only_the_selected_document(seeded_store, embedder):
    llm = FakeLLM("## Objective\nStudy neural networks [S1].\n## Methodology\nNot stated.")
    result = _pipeline(seeded_store, embedder, llm).summarize_document("docA")

    assert result.kind == "summary"
    assert result.sources
    assert {source.doc_id for source in result.sources} == {"docA"}
    assert "## Objective" in result.answer


def test_summary_of_unknown_document_returns_not_found(seeded_store, embedder):
    llm = FakeLLM("should not run")
    result = _pipeline(seeded_store, embedder, llm).summarize_document("missing-doc")
    assert result.found is False
    assert result.answer == NOT_FOUND_PHRASE
    assert llm.calls == []


def test_comparison_includes_sources_from_both_documents(seeded_store, embedder):
    llm = FakeLLM("Both increased over time [S1][S3]. Only A used images [S2].")
    result = _pipeline(seeded_store, embedder, llm).compare_documents("docA", "docB")

    assert result.kind == "comparison"
    names = {source.doc_name for source in result.sources}
    assert names == {"ai-report.pdf", "finance-report.pdf"}
    assert "[S1][S3]" in result.answer
    assert "Document A" in llm.calls[0]


def test_comparison_rejects_the_same_document_twice(seeded_store, embedder):
    with pytest.raises(RetrievalError):
        _pipeline(seeded_store, embedder, FakeLLM("x")).compare_documents("docA", "docA")


def test_answer_to_dict_is_serialisable(seeded_store, embedder):
    result = _pipeline(seeded_store, embedder, FakeLLM("Text [S1].")).answer("neural networks")
    payload = result.to_dict()
    assert payload["found"] is True
    assert payload["sources"][0]["page_number"] >= 1
    assert isinstance(payload["removed_citations"], list)
