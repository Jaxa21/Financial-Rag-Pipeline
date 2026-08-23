"""
Warstwa RAG: dzieli dokumenty na chunki, liczy embeddingi i buduje/wczytuje
lokalną bazę wektorową Chroma.

Świadomy wybór: embeddingi liczymy LOKALNIE (sentence-transformers), więc
ten etap jest całkowicie darmowy i nie zużywa budżetu OpenAI. Płatne
wywołania LLM rezerwujemy wyłącznie na etap structured extraction
(extract.py), gdzie faktycznie potrzebujemy jakości GPT-4o-mini.
"""

from pathlib import Path
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from config import CHUNK_SIZE, CHUNK_OVERLAP, EMBEDDING_MODEL, CHROMA_PERSIST_DIR


def get_embedding_model() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)


def chunk_documents(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    return splitter.split_documents(documents)


def build_vectorstore(
    documents: list[Document],
    persist_directory: Path = CHROMA_PERSIST_DIR,
) -> Chroma:
    """Chunkuje dokumenty i zapisuje je jako embeddingi w lokalnej bazie Chroma."""
    chunks = chunk_documents(documents)
    embeddings = get_embedding_model()
    persist_directory.parent.mkdir(parents=True, exist_ok=True)
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(persist_directory),
        collection_name="financial_docs",
    )
    return vectorstore


def load_vectorstore(persist_directory: Path = CHROMA_PERSIST_DIR) -> Chroma:
    """Wczytuje istniejącą bazę Chroma z dysku (bez ponownego liczenia embeddingów)."""
    embeddings = get_embedding_model()
    return Chroma(
        persist_directory=str(persist_directory),
        embedding_function=embeddings,
        collection_name="financial_docs",
    )
