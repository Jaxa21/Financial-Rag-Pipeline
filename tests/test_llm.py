from __future__ import annotations

import pytest
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI

from financial_rag.config import Settings
from financial_rag.llm import build_chat_model, is_quota_error


def test_openai_model_is_built_with_key() -> None:
    model = build_chat_model(Settings(llm_provider="openai", openai_api_key="sk-test"))

    assert isinstance(model, ChatOpenAI)


def test_google_model_is_built_with_key() -> None:
    settings = Settings(
        llm_provider="google", google_api_key="test-key", llm_model="gemini-3.8-flash"
    )

    model = build_chat_model(settings)

    assert isinstance(model, ChatGoogleGenerativeAI)
    assert model.model.endswith("gemini-3.8-flash")


@pytest.mark.parametrize(
    ("provider", "variable"), [("openai", "OPENAI_API_KEY"), ("google", "GOOGLE_API_KEY")]
)
def test_missing_key_names_the_variable(provider: str, variable: str) -> None:
    with pytest.raises(RuntimeError, match=variable):
        build_chat_model(Settings(llm_provider=provider))


def test_unknown_provider_is_rejected() -> None:
    with pytest.raises(ValueError, match="LLM_PROVIDER"):
        build_chat_model(Settings(llm_provider="anthropic-typo", openai_api_key="sk-test"))


def test_rate_limiter_is_attached_when_configured() -> None:
    settings = Settings(llm_provider="google", google_api_key="key", llm_requests_per_minute=4)

    assert build_chat_model(settings).rate_limiter is not None
    assert build_chat_model(Settings(openai_api_key="sk-test")).rate_limiter is None


class QuotaError(Exception):
    code = 429


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        (QuotaError("too many requests"), True),
        (RuntimeError("429 RESOURCE_EXHAUSTED. Quota exceeded"), True),
        (RuntimeError("503 UNAVAILABLE. high demand"), False),
        (ValueError("bad output"), False),
    ],
)
def test_quota_errors_are_recognised(error: Exception, expected: bool) -> None:
    assert is_quota_error(error) is expected
