from __future__ import annotations

import os
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Settings:
    openai_api_key: str | None = None
    llm_model: str = "gpt-4o-mini"
    llm_temperature: float = 0.0
    llm_timeout: float = 60.0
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
        env_values: dict[str, object] = {
            "openai_api_key": os.getenv("OPENAI_API_KEY") or None,
            "llm_model": os.getenv("LLM_MODEL") or cls.llm_model,
            "embedding_model": os.getenv("EMBEDDING_MODEL") or cls.embedding_model,
            "sec_user_agent": os.getenv("SEC_USER_AGENT") or None,
        }
        if os.getenv("OUTPUT_DIR"):
            env_values["output_dir"] = Path(os.environ["OUTPUT_DIR"])
        known = {field.name for field in fields(cls)}
        unknown = set(overrides) - known
        if unknown:
            raise TypeError(f"Unknown settings: {', '.join(sorted(unknown))}")
        env_values.update({key: value for key, value in overrides.items() if value is not None})
        return cls(**env_values)
