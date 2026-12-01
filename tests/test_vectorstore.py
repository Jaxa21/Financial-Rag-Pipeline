from __future__ import annotations

from langchain_core.embeddings import Embeddings

from financial_rag.config import Settings
from financial_rag.ingest import load_local_documents
from financial_rag.vectorstore import build_vectorstore, chunk_documents, chunk_id
from tests.conftest import SAMPLE_DATA


def indexed_ids(settings: Settings, embeddings: Embeddings, documents: list) -> list[str]:
    return build_vectorstore(documents, embeddings, settings).get()["ids"]


def test_rebuilding_the_index_does_not_duplicate_chunks(
    settings: Settings, embeddings: Embeddings
) -> None:
    documents = load_local_documents(SAMPLE_DATA)
    expected = {
        chunk_id(chunk)
        for chunk in chunk_documents(documents, settings.chunk_size, settings.chunk_overlap)
    }

    first = indexed_ids(settings, embeddings, documents)
    second = indexed_ids(settings, embeddings, documents)

    assert set(first) == set(second) == expected
    assert len(second) == len(expected)


def test_rebuilding_with_other_documents_removes_stale_chunks(
    settings: Settings, embeddings: Embeddings
) -> None:
    documents = load_local_documents(SAMPLE_DATA)
    indexed_ids(settings, embeddings, documents)

    store = build_vectorstore(documents[:1], embeddings, settings)

    assert {meta["source"] for meta in store.get()["metadatas"]} == {
        documents[0].metadata["source"]
    }


def test_duplicate_documents_are_indexed_once(settings: Settings, embeddings: Embeddings) -> None:
    documents = load_local_documents(SAMPLE_DATA)

    once = indexed_ids(settings, embeddings, documents)
    twice = indexed_ids(settings, embeddings, documents + documents)

    assert sorted(once) == sorted(twice)


def test_chunk_ids_are_deterministic(settings: Settings) -> None:
    documents = load_local_documents(SAMPLE_DATA)
    chunks = chunk_documents(documents, settings.chunk_size, settings.chunk_overlap)

    assert [chunk_id(chunk) for chunk in chunks] == [chunk_id(chunk) for chunk in chunks]
    assert all(chunk.metadata["start_index"] >= 0 for chunk in chunks)
