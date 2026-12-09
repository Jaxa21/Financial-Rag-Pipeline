from __future__ import annotations

import hashlib
import logging
import threading
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import date
from typing import Annotated, Literal

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, status
from langchain_core.embeddings import Embeddings
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from financial_rag import __version__
from financial_rag.cache import JsonCache
from financial_rag.config import Settings
from financial_rag.extract import InsightExtractor, NoContextError, build_extraction_chain
from financial_rag.ingest import make_document
from financial_rag.llm import is_quota_error
from financial_rag.schema import DocumentAssessment, FinancialInsight
from financial_rag.vectorstore import ephemeral_vectorstore, get_embedding_model

logger = logging.getLogger(__name__)

MAX_TEXT_CHARS = 300_000


class AnalyzeRequest(BaseModel):
    ticker: str = Field(
        min_length=1, max_length=10, pattern=r"^[A-Za-z][A-Za-z.\-]*$", examples=["AAPL"]
    )
    text: str = Field(
        min_length=20,
        max_length=MAX_TEXT_CHARS,
        description="Document text: a filing section, an article or a transcript.",
    )
    doc_type: str = Field(default="text", max_length=40, examples=["10-K"])
    published: date | None = Field(default=None, examples=["2026-11-03"])
    source: str | None = Field(
        default=None,
        max_length=500,
        description="URL or name of the document. Defaults to a hash of the text.",
    )


class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    llm_provider: str
    llm_model: str
    llm_ready: bool


class ServiceState:
    def __init__(
        self,
        settings: Settings,
        embeddings: Embeddings,
        chain: Runnable | None,
        chain_factory: Callable[[Settings], Runnable],
    ) -> None:
        self.settings = settings
        self.embeddings = embeddings
        self.cache = JsonCache(settings.cache_dir, DocumentAssessment)
        self._chain = chain
        self._chain_factory = chain_factory
        self._lock = threading.Lock()

    @property
    def llm_ready(self) -> bool:
        if self._chain is not None:
            return True
        try:
            self.chain()
        except (RuntimeError, ValueError):
            return False
        return True

    def chain(self) -> Runnable:
        with self._lock:
            if self._chain is None:
                self._chain = self._chain_factory(self.settings)
            return self._chain


def get_service(request: Request) -> ServiceState:
    return request.app.state.service


Service = Annotated[ServiceState, Depends(get_service)]


def create_app(
    settings: Settings | None = None,
    embeddings: Embeddings | None = None,
    chain: Runnable | None = None,
    chain_factory: Callable[[Settings], Runnable] = build_extraction_chain,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        if settings is None:
            load_dotenv()
        resolved = settings or Settings.from_env()
        model = embeddings or get_embedding_model(resolved.embedding_model)
        app.state.service = ServiceState(resolved, model, chain, chain_factory)
        logger.info("API ready with %s model %s", resolved.llm_provider, resolved.llm_model)
        yield

    app = FastAPI(
        title="Financial RAG API",
        version=__version__,
        summary="Structured, grounded sentiment and risk extraction from financial documents.",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=HealthResponse)
    def health(service: Service) -> HealthResponse:
        return HealthResponse(
            version=__version__,
            llm_provider=service.settings.llm_provider,
            llm_model=service.settings.llm_model,
            llm_ready=service.llm_ready,
        )

    @app.post(
        "/analyze",
        response_model=FinancialInsight,
        responses={
            429: {"description": "LLM quota exhausted"},
            502: {"description": "LLM provider error"},
            503: {"description": "LLM is not configured"},
        },
    )
    def analyze(payload: AnalyzeRequest, service: Service) -> FinancialInsight:
        try:
            chain = service.chain()
        except (RuntimeError, ValueError) as error:
            raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(error)) from error
        digest = hashlib.sha256(payload.text.encode("utf-8")).hexdigest()[:16]
        document = make_document(
            payload.text,
            payload.ticker,
            payload.source or f"api:{digest}",
            payload.doc_type,
            payload.published,
        )
        with ephemeral_vectorstore([document], service.embeddings, service.settings) as store:
            extractor = InsightExtractor(store, chain, service.settings, service.cache)
            try:
                return extractor.extract(document)
            except NoContextError as error:
                raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)) from error
            except Exception as error:
                if is_quota_error(error):
                    raise HTTPException(
                        status.HTTP_429_TOO_MANY_REQUESTS, "LLM quota exhausted, try again later"
                    ) from error
                logger.exception("LLM call failed for %s", payload.ticker)
                raise HTTPException(
                    status.HTTP_502_BAD_GATEWAY, f"LLM provider error: {error}"
                ) from error

    return app
