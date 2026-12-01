from __future__ import annotations

from datetime import date

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from financial_rag.cache import JsonCache
from financial_rag.config import Settings
from financial_rag.extract import (
    EXTRACTION_PROMPT,
    InsightExtractor,
    NoContextError,
    build_extraction_chain,
    is_grounded,
    retrieve_chunks,
)
from financial_rag.ingest import load_local_documents
from financial_rag.schema import DocumentAssessment
from financial_rag.vectorstore import build_vectorstore
from tests.conftest import SAMPLE_DATA, FakeChain


@pytest.fixture
def documents() -> list[Document]:
    return load_local_documents(SAMPLE_DATA)


@pytest.fixture
def store(documents: list[Document], embeddings: Embeddings, settings: Settings):
    return build_vectorstore(documents, embeddings, settings)


def find(documents: list[Document], source_prefix: str) -> Document:
    return next(doc for doc in documents if doc.metadata["source"].startswith(source_prefix))


def test_retrieval_only_returns_chunks_of_the_requested_document(
    store, documents: list[Document], settings: Settings
) -> None:
    source = find(documents, "AAPL_2026-07-30").metadata["source"]

    chunks = retrieve_chunks(store, "AAPL", source, k=settings.retrieval_k)

    assert chunks
    assert {chunk.metadata["source"] for chunk in chunks} == {source}
    assert len({chunk.page_content for chunk in chunks}) == len(chunks)
    starts = [chunk.metadata["start_index"] for chunk in chunks]
    assert starts == sorted(starts)


def test_retrieval_does_not_fall_back_to_other_companies(store) -> None:
    with pytest.raises(NoContextError):
        retrieve_chunks(store, "MSFT", "MSFT_2026-01-01_news.txt", k=4)


def test_insight_identity_comes_from_metadata_not_from_the_llm(
    store, documents: list[Document], settings: Settings
) -> None:
    document = find(documents, "TSLA_2026-07-24")

    insight = InsightExtractor(store, FakeChain(score=-0.4), settings).extract(document)

    assert insight.ticker == "TSLA"
    assert insight.source == document.metadata["source"]
    assert insight.doc_type == "news"
    assert insight.published == date(2026, 7, 24)
    assert insight.sentiment_label == "negative"
    assert insight.evidence_grounded is True
    assert insight.model == settings.llm_model


def test_evidence_that_is_not_in_the_context_is_flagged(
    store, documents: list[Document], settings: Settings
) -> None:
    chain = FakeChain(evidence="Revenue tripled thanks to a new line of flying cars.")

    insight = InsightExtractor(store, chain, settings).extract(find(documents, "NVDA"))

    assert insight.evidence_grounded is False


def test_cached_assessments_are_not_requested_twice(
    store, documents: list[Document], settings: Settings
) -> None:
    chain = FakeChain()
    cache = JsonCache(settings.cache_dir, DocumentAssessment)
    document = find(documents, "AAPL_2026-08-21")

    first = InsightExtractor(store, chain, settings, cache).extract(document)
    second = InsightExtractor(store, chain, settings, cache).extract(document)

    assert len(chain.calls) == 1
    assert first == second


def test_failures_are_collected_and_other_documents_still_processed(
    store, documents: list[Document], settings: Settings
) -> None:
    result = InsightExtractor(store, FakeChain(fail_for={"TSLA"}), settings).extract_many(documents)

    assert {insight.ticker for insight in result.insights} == {"AAPL", "NVDA"}
    assert len(result.insights) == 4
    assert [doc.metadata["ticker"] for doc, _ in result.failures] == ["TSLA", "TSLA"]


def test_grounding_ignores_case_quotes_and_whitespace() -> None:
    chunks = [Document(page_content="Management said it’s  monitoring\nexport rules closely.")]

    assert is_grounded("management said it's monitoring export rules closely.", chunks)
    assert not is_grounded("export rules", chunks)
    assert not is_grounded("Management said it is ignoring export rules.", chunks)


def test_prompt_exposes_expected_variables() -> None:
    assert set(EXTRACTION_PROMPT.input_variables) == {"ticker", "doc_type", "published", "context"}


def test_chain_requires_api_key(settings: Settings) -> None:
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        build_extraction_chain(Settings(openai_api_key=None, output_dir=settings.output_dir))


def test_quota_error_stops_the_run_without_more_llm_calls(
    store, documents: list[Document], settings: Settings
) -> None:
    class QuotaChain(FakeChain):
        def invoke(self, inputs):
            self.calls.append(inputs)
            raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")

    chain = QuotaChain()

    result = InsightExtractor(store, chain, settings).extract_many(documents)

    assert len(chain.calls) == 1
    assert result.insights == []
    assert len(result.failures) == len(documents)
    assert result.failures[-1][1] == "skipped: quota exhausted"
