from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from financial_rag.config import Settings
from financial_rag.schema import DocumentAssessment, FinancialInsight

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT_VARIABLES = (
    "LLM_PROVIDER",
    "LLM_MODEL",
    "LLM_REQUESTS_PER_MINUTE",
    "LLM_TIMEOUT",
    "OPENAI_API_KEY",
    "GOOGLE_API_KEY",
    "GEMINI_API_KEY",
    "EMBEDDING_MODEL",
    "SEC_USER_AGENT",
    "OUTPUT_DIR",
)
SAMPLE_DATA = ROOT / "sample_data"


class FakeChain:
    def __init__(
        self,
        score: float = -0.4,
        evidence: str | None = None,
        fail_for: set[str] | None = None,
    ) -> None:
        self.score = score
        self.evidence = evidence
        self.fail_for = fail_for or set()
        self.calls: list[dict[str, Any]] = []

    def invoke(self, inputs: dict[str, Any]) -> DocumentAssessment:
        self.calls.append(inputs)
        if inputs["ticker"] in self.fail_for:
            raise RuntimeError("simulated LLM failure")
        first_chunk = inputs["context"].split("] ", 1)[1]
        return DocumentAssessment(
            company_name="Test Corp",
            sentiment_score=self.score,
            key_risk_factor="test risk",
            evidence=self.evidence if self.evidence is not None else first_chunk[:80],
            confidence=0.8,
        )


class FailingChain(FakeChain):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    def invoke(self, inputs: dict[str, Any]) -> DocumentAssessment:
        self.calls.append(inputs)
        raise self.error


def make_insight(
    ticker: str,
    score: float,
    confidence: float = 1.0,
    published: date | None = date(2026, 8, 3),
    grounded: bool = True,
    risk: str = "risk",
    source: str = "doc.txt",
) -> FinancialInsight:
    return FinancialInsight(
        ticker=ticker,
        source=source,
        doc_type="news",
        published=published,
        company_name=f"{ticker} Inc.",
        sentiment_score=score,
        key_risk_factor=risk,
        evidence=f"evidence for {risk}",
        evidence_grounded=grounded,
        confidence=confidence,
        n_chunks=2,
        model="test-model",
    )


@pytest.fixture(autouse=True)
def isolated_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ENVIRONMENT_VARIABLES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("financial_rag.cli.load_dotenv", lambda: None)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return Settings(
        openai_api_key="test-key",
        sample_data_dir=SAMPLE_DATA,
        output_dir=tmp_path / "outputs",
        chunk_size=400,
        chunk_overlap=40,
        retrieval_k=2,
    )


@pytest.fixture
def embeddings() -> DeterministicFakeEmbedding:
    return DeterministicFakeEmbedding(size=32)
