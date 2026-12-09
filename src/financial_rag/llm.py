from __future__ import annotations

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import Runnable
from pydantic import BaseModel, ValidationError

from financial_rag.config import PROVIDERS, Settings

RETRYABLE_OUTPUT_ERRORS = (ValidationError, OutputParserException)
QUOTA_MARKERS = ("RESOURCE_EXHAUSTED", "insufficient_quota", "quota")
MISSING_KEY_HINTS = {
    "openai": "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.",
    "google": "GOOGLE_API_KEY is not set. Create a key in Google AI Studio and add it to .env.",
}


def build_rate_limiter(requests_per_minute: float | None) -> InMemoryRateLimiter | None:
    if not requests_per_minute or requests_per_minute <= 0:
        return None
    return InMemoryRateLimiter(
        requests_per_second=requests_per_minute / 60,
        check_every_n_seconds=0.1,
        max_bucket_size=1,
    )


def is_quota_error(error: BaseException) -> bool:
    status = getattr(error, "status_code", None) or getattr(error, "code", None)
    if status == 429:
        return True
    text = str(error)
    return any(marker in text for marker in QUOTA_MARKERS)


def build_chat_model(settings: Settings) -> BaseChatModel:
    provider = settings.llm_provider
    if provider not in PROVIDERS:
        raise ValueError(
            f"Unknown LLM_PROVIDER {provider!r}, expected one of: {', '.join(PROVIDERS)}"
        )
    api_key = settings.openai_api_key if provider == "openai" else settings.google_api_key
    if not api_key:
        raise RuntimeError(MISSING_KEY_HINTS[provider])
    common = {
        "model": settings.llm_model,
        "temperature": settings.llm_temperature,
        "timeout": settings.llm_timeout,
        "max_retries": 2,
        "rate_limiter": build_rate_limiter(settings.llm_requests_per_minute),
    }
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(api_key=api_key, **common)
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(google_api_key=api_key, **common)


def build_structured_chain(
    settings: Settings, prompt: ChatPromptTemplate, schema: type[BaseModel]
) -> Runnable:
    llm = build_chat_model(settings)
    return (prompt | llm.with_structured_output(schema)).with_retry(
        retry_if_exception_type=RETRYABLE_OUTPUT_ERRORS, stop_after_attempt=3
    )
