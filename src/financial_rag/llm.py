from __future__ import annotations

from langchain_core.exceptions import OutputParserException
from langchain_core.language_models import BaseChatModel
from langchain_core.rate_limiters import InMemoryRateLimiter
from pydantic import ValidationError

from financial_rag.config import PROVIDERS, Settings

RETRYABLE_OUTPUT_ERRORS = (ValidationError, OutputParserException)
QUOTA_MARKERS = ("RESOURCE_EXHAUSTED", "insufficient_quota", "quota")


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
    rate_limiter = build_rate_limiter(settings.llm_requests_per_minute)
    if settings.llm_provider == "openai":
        if not settings.openai_api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            api_key=settings.openai_api_key,
            timeout=settings.llm_timeout,
            max_retries=2,
            rate_limiter=rate_limiter,
        )
    if settings.llm_provider == "google":
        if not settings.google_api_key:
            raise RuntimeError(
                "GOOGLE_API_KEY is not set. Create a key in Google AI Studio and add it to .env."
            )
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(
            model=settings.llm_model,
            temperature=settings.llm_temperature,
            google_api_key=settings.google_api_key,
            timeout=settings.llm_timeout,
            max_retries=2,
            rate_limiter=rate_limiter,
        )
    raise ValueError(
        f"Unknown LLM_PROVIDER {settings.llm_provider!r}, expected one of: {', '.join(PROVIDERS)}"
    )
