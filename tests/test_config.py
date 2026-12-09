from __future__ import annotations

import pytest

from financial_rag.config import Settings


def test_settings_from_env_reads_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("LLM_MODEL", "gpt-test")
    monkeypatch.setenv("LLM_TIMEOUT", "240")

    settings = Settings.from_env(retrieval_k=7)

    assert settings.openai_api_key == "sk-test"
    assert settings.llm_model == "gpt-test"
    assert settings.retrieval_k == 7
    assert settings.llm_timeout == 240
    assert settings.sec_user_agent is None


def test_settings_from_env_rejects_unknown_overrides() -> None:
    with pytest.raises(TypeError):
        Settings.from_env(retrieval_top=3)


def test_provider_from_env_picks_its_default_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "Google")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    settings = Settings.from_env()

    assert settings.llm_provider == "google"
    assert settings.llm_model == "gemini-3.5-flash-lite"
    assert settings.google_api_key == "test-key"


def test_explicit_model_overrides_provider_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_PROVIDER", "google")
    monkeypatch.setenv("LLM_MODEL", "gemini-custom")

    assert Settings.from_env().llm_model == "gemini-custom"
