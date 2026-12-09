from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from datetime import date
from typing import Any

from langchain_core.documents import Document

from financial_rag.ingest import make_document

logger = logging.getLogger(__name__)

SECTIONS: dict[str, dict[str, str]] = {
    "10-K": {
        "Risk Factors": "Item 1A",
        "Management's Discussion and Analysis": "Item 7",
    },
    "10-Q": {
        "Management's Discussion and Analysis": "Part I, Item 2",
        "Risk Factors": "Part II, Item 1A",
    },
}


def combine_sections(report: Any, form: str, max_chars: int) -> str:
    sections = [
        (name, text.strip())
        for name, item in SECTIONS[form].items()
        if (text := report.get(item)) and text.strip()
    ]
    if not sections:
        return ""
    budget = max_chars // len(sections)
    return "\n\n".join(f"{name}\n\n{text[:budget]}" for name, text in sections)


def fetch_sec_filings(
    tickers: Iterable[str],
    user_agent: str | None,
    forms: Sequence[str] = ("10-K",),
    filings_per_ticker: int = 1,
    max_chars: int = 200_000,
    company_factory: Callable[[str], Any] | None = None,
) -> list[Document]:
    if not user_agent or "@" not in user_agent:
        raise ValueError(
            "SEC EDGAR requires a User-Agent with a contact e-mail. "
            "Set SEC_USER_AGENT, e.g. 'Jane Doe jane.doe@example.com'."
        )
    if company_factory is None:
        import edgar

        edgar.set_identity(user_agent)
        company_factory = edgar.Company
    documents: list[Document] = []
    for ticker in tickers:
        try:
            filings = company_factory(ticker).get_filings(form=list(forms), amendments=False)
            latest = list(filings.head(filings_per_ticker))
        except Exception as error:
            logger.warning("Skipping %s: %s", ticker, error)
            continue
        if not latest:
            logger.warning("No %s filings found for %s", "/".join(forms), ticker)
        for filing in latest:
            try:
                text = combine_sections(filing.obj(), filing.form, max_chars)
                source = filing.filing_url
            except Exception as error:
                logger.warning("Could not read %s %s: %s", ticker, filing.form, error)
                continue
            if not text:
                logger.warning("No Risk Factors or MD&A found in %s", source)
                continue
            published = date.fromisoformat(str(filing.filing_date))
            documents.append(make_document(text, ticker, source, filing.form, published))
    return documents
