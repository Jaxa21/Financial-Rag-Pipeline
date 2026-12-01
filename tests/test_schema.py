from __future__ import annotations

import pytest
from pydantic import ValidationError

from financial_rag.config import Settings
from financial_rag.schema import DocumentAssessment, label_from_score
from tests.conftest import make_insight


@pytest.mark.parametrize(
    ("score", "label"),
    [
        (-1.0, "negative"),
        (-0.15, "negative"),
        (-0.1, "neutral"),
        (0.0, "neutral"),
        (0.14, "neutral"),
        (0.15, "positive"),
        (1.0, "positive"),
    ],
)
def test_label_is_derived_from_score(score: float, label: str) -> None:
    assert label_from_score(score) == label


def test_label_is_part_of_the_serialized_insight() -> None:
    dumped = make_insight("AAPL", 0.6).model_dump()

    assert dumped["sentiment_label"] == "positive"


@pytest.mark.parametrize("field", ["sentiment_score", "confidence"])
def test_out_of_range_values_are_rejected(field: str) -> None:
    values = {
        "company_name": "Apple Inc.",
        "sentiment_score": 0.2,
        "key_risk_factor": "supply chain",
        "evidence": "Supply is concentrated.",
        "confidence": 0.5,
    }
    values[field] = 1.5

    with pytest.raises(ValidationError):
        DocumentAssessment(**values)


def test_settings_from_env_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "gpt-test")
    monkeypatch.setenv("LLM_TIMEOUT", "240")
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)

    settings = Settings.from_env(retrieval_k=7)

    assert settings.openai_api_key == "sk-test"
    assert settings.llm_model == "gpt-test"
    assert settings.retrieval_k == 7
    assert settings.llm_timeout == 240
    assert settings.sec_user_agent is None


def test_settings_from_env_rejects_unknown_overrides() -> None:
    with pytest.raises(TypeError):
        Settings.from_env(retrieval_top=3)
