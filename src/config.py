"""Centralna konfiguracja pipeline'u. Wartości można nadpisać przez zmienne środowiskowe / .env"""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Ścieżki ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_DATA_DIR = PROJECT_ROOT / "sample_data"
CHROMA_PERSIST_DIR = PROJECT_ROOT / "outputs" / "chroma_db"
RESULTS_CSV_PATH = PROJECT_ROOT / "outputs" / "insights.csv"

# --- OpenAI / LLM ---
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")  # tanio: grosze za tysiące zapytań
LLM_TEMPERATURE = 0  # 0 = deterministyczna, powtarzalna ekstrakcja danych

# --- Embeddingi (lokalne, darmowe -> nie zużywają budżetu OpenAI) ---
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# --- Chunking ---
CHUNK_SIZE = 800
CHUNK_OVERLAP = 100

# --- Retrieval ---
RETRIEVAL_K = 4  # ile chunków pobieramy z bazy wektorowej dla danego tickera
