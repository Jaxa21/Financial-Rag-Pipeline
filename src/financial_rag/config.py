from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path

PROVIDERS = ("openai", "google")
DEFAULT_MODELS = {"openai": "gpt-4o-mini", "google": "gemini-3.5-flash-lite"}


@dataclass(frozen=True)
class Settings:
    llm_provider: str = "openai"
    openai_api_key: str | None = None
    google_api_key: str | None = None
    llm_model: str = DEFAULT_MODELS["openai"]
    llm_temperature: float = 0.0
    llm_timeout: float = 180.0
    llm_requests_per_minute: float | None = None
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    chunk_size: int = 800
    chunk_overlap: int = 100
    retrieval_k: int = 4
    collection_name: str = "financial_docs"
    sample_data_dir: Path = Path("sample_data")
    output_dir: Path = Path("outputs")
    sec_user_agent: str | None = None
    sec_max_chars: int = 200_000

    @property
    def chroma_dir(self) -> Path:
        return self.output_dir / "chroma_db"

    @property
    def cache_dir(self) -> Path:
        return self.output_dir / "cache"

    @classmethod
    def from_env(cls, **overrides: object) -> Settings:
        provider = str(overrides.get("llm_provider") or os.getenv("LLM_PROVIDER") or "openai")
        provider = provider.strip().lower()
        env_values: dict[str, object] = {
            "llm_provider": provider,
            "openai_api_key": os.getenv("OPENAI_API_KEY") or None,
            "google_api_key": os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY") or None,
            "llm_model": os.getenv("LLM_MODEL") or DEFAULT_MODELS.get(provider, cls.llm_model),
            "embedding_model": os.getenv("EMBEDDING_MODEL") or cls.embedding_model,
            "sec_user_agent": os.getenv("SEC_USER_AGENT") or None,
        }
        if os.getenv("LLM_TIMEOUT"):
            env_values["llm_timeout"] = float(os.environ["LLM_TIMEOUT"])
        if os.getenv("LLM_REQUESTS_PER_MINUTE"):
            env_values["llm_requests_per_minute"] = float(os.environ["LLM_REQUESTS_PER_MINUTE"])
        if os.getenv("OUTPUT_DIR"):
            env_values["output_dir"] = Path(os.environ["OUTPUT_DIR"])
        known = {field.name for field in fields(cls)}
        unknown = set(overrides) - known
        if unknown:
            raise TypeError(f"Unknown settings: {', '.join(sorted(unknown))}")
        env_values.update({key: value for key, value in overrides.items() if value is not None})
        return cls(**env_values)
