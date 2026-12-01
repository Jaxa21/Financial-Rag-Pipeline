from __future__ import annotations

import hashlib
import logging

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from financial_rag.config import Settings

logger = logging.getLogger(__name__)

BATCH_SIZE = 1000


def get_embedding_model(model_name: str) -> Embeddings:
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=model_name)


def chunk_documents(
    documents: list[Document], chunk_size: int, chunk_overlap: int
) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        add_start_index=True,
    )
    return splitter.split_documents(documents)


def chunk_id(chunk: Document) -> str:
    metadata = chunk.metadata
    key = "\x1f".join(
        (
            metadata["ticker"],
            metadata["source"],
            str(metadata.get("start_index", "")),
            chunk.page_content,
        )
    )
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


def build_vectorstore(
    documents: list[Document], embeddings: Embeddings, settings: Settings
) -> Chroma:
    chunks = chunk_documents(documents, settings.chunk_size, settings.chunk_overlap)
    unique = {chunk_id(chunk): chunk for chunk in chunks}
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    store = Chroma(
        collection_name=settings.collection_name,
        embedding_function=embeddings,
        persist_directory=str(settings.chroma_dir),
    )
    store.reset_collection()
    ids = list(unique)
    batch = list(unique.values())
    for start in range(0, len(ids), BATCH_SIZE):
        store.add_documents(batch[start : start + BATCH_SIZE], ids=ids[start : start + BATCH_SIZE])
    logger.info("Indexed %d chunks from %d documents", len(ids), len(documents))
    return store
