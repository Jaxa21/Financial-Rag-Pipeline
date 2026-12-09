from __future__ import annotations

from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient
from langchain_core.embeddings import Embeddings

from financial_rag.api import create_app
from financial_rag.config import Settings
from tests.conftest import SAMPLE_DATA, FakeChain

FILING = (SAMPLE_DATA / "NVDA_2026-08-26_earnings_call.txt").read_text(encoding="utf-8")
NEWS = (SAMPLE_DATA / "TSLA_2026-07-24_news.txt").read_text(encoding="utf-8")


class FailingChain(FakeChain):
    def __init__(self, error: Exception) -> None:
        super().__init__()
        self.error = error

    def invoke(self, inputs: dict) -> None:
        self.calls.append(inputs)
        raise self.error


@pytest.fixture
def chain() -> FakeChain:
    return FakeChain(score=0.45)


@pytest.fixture
def client(settings: Settings, embeddings: Embeddings, chain: FakeChain) -> Iterator[TestClient]:
    app = create_app(settings=settings, embeddings=embeddings, chain=chain)
    with TestClient(app) as test_client:
        yield test_client


def make_client(settings: Settings, embeddings: Embeddings, **kwargs: object) -> TestClient:
    return TestClient(create_app(settings=settings, embeddings=embeddings, **kwargs))


def test_health_reports_model_and_readiness(client: TestClient, settings: Settings) -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "version": response.json()["version"],
        "llm_provider": settings.llm_provider,
        "llm_model": settings.llm_model,
        "llm_ready": True,
    }


def test_analyze_returns_a_structured_insight(client: TestClient, chain: FakeChain) -> None:
    response = client.post(
        "/analyze",
        json={
            "ticker": "nvda",
            "text": FILING,
            "doc_type": "earnings_call",
            "published": "2026-08-26",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["ticker"] == "NVDA"
    assert body["doc_type"] == "earnings_call"
    assert body["published"] == "2026-08-26"
    assert body["sentiment_score"] == 0.45
    assert body["sentiment_label"] == "positive"
    assert body["evidence_grounded"] is True
    assert body["source"].startswith("api:")
    assert body["n_chunks"] >= 2
    assert chain.calls[0]["ticker"] == "NVDA"


def test_requests_do_not_see_each_others_text(client: TestClient, chain: FakeChain) -> None:
    client.post("/analyze", json={"ticker": "NVDA", "text": FILING})
    client.post("/analyze", json={"ticker": "TSLA", "text": NEWS})

    assert "NVIDIA" not in chain.calls[1]["context"]
    assert "Tesla" in chain.calls[1]["context"]


def test_identical_requests_are_served_from_cache(client: TestClient, chain: FakeChain) -> None:
    payload = {"ticker": "TSLA", "text": NEWS, "source": "tsla-news"}

    first = client.post("/analyze", json=payload)
    second = client.post("/analyze", json=payload)

    assert first.json() == second.json()
    assert len(chain.calls) == 1


@pytest.mark.parametrize(
    "payload",
    [
        {"ticker": "AAPL", "text": "too short"},
        {"ticker": "", "text": NEWS},
        {"ticker": "AAPL; DROP", "text": NEWS},
        {"ticker": "AAPL", "text": NEWS, "published": "not a date"},
        {"text": NEWS},
    ],
)
def test_invalid_requests_are_rejected(client: TestClient, payload: dict) -> None:
    assert client.post("/analyze", json=payload).status_code == 422


def test_missing_api_key_returns_503(settings: Settings, embeddings: Embeddings) -> None:
    unconfigured = Settings(llm_provider="google", output_dir=settings.output_dir)

    with make_client(unconfigured, embeddings) as client:
        health = client.get("/health").json()
        response = client.post("/analyze", json={"ticker": "TSLA", "text": NEWS})

    assert health["llm_ready"] is False
    assert response.status_code == 503
    assert "GOOGLE_API_KEY" in response.json()["detail"]


@pytest.mark.parametrize(
    ("error", "expected_status"),
    [
        (RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded"), 429),
        (RuntimeError("503 UNAVAILABLE: model overloaded"), 502),
    ],
)
def test_llm_errors_map_to_http_status(
    settings: Settings, embeddings: Embeddings, error: Exception, expected_status: int
) -> None:
    with make_client(settings, embeddings, chain=FailingChain(error)) as client:
        response = client.post("/analyze", json={"ticker": "TSLA", "text": NEWS})

    assert response.status_code == expected_status


def test_openapi_schema_documents_the_endpoint(client: TestClient) -> None:
    schema = client.get("/openapi.json").json()

    assert "/analyze" in schema["paths"]
    assert "AnalyzeRequest" in schema["components"]["schemas"]
    assert "FinancialInsight" in schema["components"]["schemas"]
