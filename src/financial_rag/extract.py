from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable

from financial_rag.cache import JsonCache, make_key
from financial_rag.config import Settings
from financial_rag.llm import RETRYABLE_OUTPUT_ERRORS, build_chat_model, is_quota_error
from financial_rag.schema import DocumentAssessment, FinancialInsight

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = (
    "You are a buy-side equity analyst. Assess the company using only the numbered context "
    "excerpts. Do not use outside knowledge. If the excerpts are short, off-topic or ambiguous, "
    "keep the sentiment close to 0 and lower the confidence instead of guessing. The evidence "
    "field must be one sentence copied word for word from the excerpts."
)
HUMAN_PROMPT = (
    "Ticker: {ticker}\n"
    "Document type: {doc_type}\n"
    "Published: {published}\n\n"
    "Context excerpts:\n{context}\n\n"
    "Return the structured assessment for {ticker}."
)
EXTRACTION_PROMPT = ChatPromptTemplate.from_messages(
    [("system", SYSTEM_PROMPT), ("human", HUMAN_PROMPT)]
)
PROMPT_FINGERPRINT = make_key(
    [SYSTEM_PROMPT, HUMAN_PROMPT, json.dumps(DocumentAssessment.model_json_schema())]
)
RETRIEVAL_QUERIES = (
    "key risks, uncertainties and headwinds for {ticker}",
    "financial performance, guidance, outlook and management commentary for {ticker}",
)
MIN_EVIDENCE_CHARS = 15
_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


class NoContextError(LookupError):
    pass


def build_extraction_chain(settings: Settings) -> Runnable:
    llm = build_chat_model(settings)
    chain = EXTRACTION_PROMPT | llm.with_structured_output(DocumentAssessment)
    return chain.with_retry(retry_if_exception_type=RETRYABLE_OUTPUT_ERRORS, stop_after_attempt=3)


def retrieve_chunks(store: Chroma, ticker: str, source: str, k: int) -> list[Document]:
    where = {"$and": [{"ticker": ticker}, {"source": source}]}
    seen: set[str] = set()
    chunks: list[Document] = []
    for template in RETRIEVAL_QUERIES:
        for chunk in store.similarity_search(template.format(ticker=ticker), k=k, filter=where):
            if chunk.page_content not in seen:
                seen.add(chunk.page_content)
                chunks.append(chunk)
    if not chunks:
        raise NoContextError(f"No indexed chunks for {ticker} in {source}")
    return sorted(chunks, key=lambda chunk: chunk.metadata.get("start_index", 0))


def format_context(chunks: list[Document]) -> str:
    return "\n\n".join(f"[{index}] {chunk.page_content}" for index, chunk in enumerate(chunks, 1))


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.translate(_QUOTES).lower()).strip()


def is_grounded(evidence: str, chunks: list[Document]) -> bool:
    needle = normalize_text(evidence).strip(" .\"'")
    if len(needle) < MIN_EVIDENCE_CHARS:
        return False
    return any(needle in normalize_text(chunk.page_content) for chunk in chunks)


@dataclass
class ExtractionResult:
    insights: list[FinancialInsight] = field(default_factory=list)
    failures: list[tuple[Document, str]] = field(default_factory=list)


class InsightExtractor:
    def __init__(
        self,
        store: Chroma,
        chain: Runnable,
        settings: Settings,
        cache: JsonCache[DocumentAssessment] | None = None,
    ) -> None:
        self.store = store
        self.chain = chain
        self.settings = settings
        self.cache = cache

    def _assess(self, inputs: dict[str, str]) -> DocumentAssessment:
        key = make_key(
            [self.settings.llm_provider, self.settings.llm_model, PROMPT_FINGERPRINT, inputs]
        )
        if self.cache is not None:
            cached = self.cache.get(key)
            if cached is not None:
                return cached
        assessment = self.chain.invoke(inputs)
        if not isinstance(assessment, DocumentAssessment):
            assessment = DocumentAssessment.model_validate(assessment)
        if self.cache is not None:
            self.cache.put(key, assessment)
        return assessment

    def extract(self, document: Document) -> FinancialInsight:
        metadata = document.metadata
        ticker, source = metadata["ticker"], metadata["source"]
        published = metadata.get("published") or ""
        chunks = retrieve_chunks(self.store, ticker, source, self.settings.retrieval_k)
        assessment = self._assess(
            {
                "ticker": ticker,
                "doc_type": metadata.get("doc_type") or "unknown",
                "published": published or "unknown",
                "context": format_context(chunks),
            }
        )
        return FinancialInsight(
            ticker=ticker,
            source=source,
            doc_type=metadata.get("doc_type") or "unknown",
            published=date.fromisoformat(published) if published else None,
            company_name=assessment.company_name,
            sentiment_score=assessment.sentiment_score,
            key_risk_factor=assessment.key_risk_factor,
            evidence=assessment.evidence,
            evidence_grounded=is_grounded(assessment.evidence, chunks),
            confidence=assessment.confidence,
            n_chunks=len(chunks),
            model=self.settings.llm_model,
        )

    def extract_many(self, documents: Iterable[Document]) -> ExtractionResult:
        result = ExtractionResult()
        pending = list(documents)
        for position, document in enumerate(pending):
            label = f"{document.metadata['ticker']} / {document.metadata['source']}"
            try:
                insight = self.extract(document)
            except Exception as error:
                logger.error("Extraction failed for %s: %s", label, error)
                result.failures.append((document, str(error)))
                if is_quota_error(error):
                    skipped = pending[position + 1 :]
                    logger.error(
                        "LLM quota exhausted, skipping %d remaining documents. Results so far "
                        "are cached, so the next run continues from here.",
                        len(skipped),
                    )
                    result.failures.extend((doc, "skipped: quota exhausted") for doc in skipped)
                    break
                continue
            logger.info(
                "%s -> sentiment %+.2f (%s), risk: %s",
                label,
                insight.sentiment_score,
                insight.sentiment_label,
                insight.key_risk_factor,
            )
            result.insights.append(insight)
        return result
