from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import date

import requests
from bs4 import BeautifulSoup
from langchain_core.documents import Document

from financial_rag.ingest import make_document

logger = logging.getLogger(__name__)

TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik:010d}.json"
ARCHIVE_URL = "https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/{document}"

_SEP = r"\.?\s*[:\-–—]?\s*"
_MDA = r"management\W{0,3}s\s+discussion"

SECTION_PATTERNS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "10-K": (
        (
            "Risk Factors",
            rf"item\s*1a{_SEP}risk\s+factors",
            rf"item\s*1b{_SEP}unresolved|item\s*1c{_SEP}cybersecurity|item\s*2{_SEP}properties",
        ),
        (
            "Management's Discussion and Analysis",
            rf"item\s*7{_SEP}{_MDA}",
            rf"item\s*7a{_SEP}quantitative|item\s*8{_SEP}financial\s+statements",
        ),
    ),
    "10-Q": (
        (
            "Management's Discussion and Analysis",
            rf"item\s*2{_SEP}{_MDA}",
            rf"item\s*3{_SEP}quantitative|item\s*4{_SEP}controls",
        ),
        (
            "Risk Factors",
            rf"item\s*1a{_SEP}risk\s+factors",
            rf"item\s*2{_SEP}unregistered|item\s*3{_SEP}defaults|item\s*5{_SEP}other\s+information"
            rf"|item\s*6{_SEP}exhibits",
        ),
    ),
}


@dataclass(frozen=True)
class Filing:
    ticker: str
    cik: int
    form: str
    filing_date: date
    accession: str
    primary_document: str

    @property
    def url(self) -> str:
        return ARCHIVE_URL.format(
            cik=self.cik,
            accession=self.accession.replace("-", ""),
            document=self.primary_document,
        )


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "ix:header"]):
        tag.decompose()
    text = soup.get_text(separator="\n").replace("\xa0", " ")
    lines = (re.sub(r"[ \t]+", " ", line).strip() for line in text.splitlines())
    return "\n".join(line for line in lines if line)


def find_section(text: str, start_pattern: str, end_pattern: str) -> str | None:
    starts = list(re.finditer(start_pattern, text, flags=re.IGNORECASE))
    ends = list(re.finditer(end_pattern, text, flags=re.IGNORECASE))
    best_start_for_end: dict[int, int] = {}
    for start in starts:
        end = next((match.start() for match in ends if match.start() > start.end()), None)
        if end is not None:
            best_start_for_end[end] = max(best_start_for_end.get(end, -1), start.start())
    if not best_start_for_end:
        return None
    end, start = max(best_start_for_end.items(), key=lambda pair: pair[0] - pair[1])
    return text[start:end].strip()


def extract_sections(text: str, form: str, max_chars: int) -> str:
    patterns = SECTION_PATTERNS.get(form, ())
    sections = []
    for name, start_pattern, end_pattern in patterns:
        body = find_section(text, start_pattern, end_pattern)
        if body:
            sections.append((name, body))
    if not sections:
        return text[:max_chars]
    budget = max_chars // len(sections)
    return "\n\n".join(f"{name}\n\n{body[:budget]}" for name, body in sections)


class SecClient:
    def __init__(
        self,
        user_agent: str | None,
        session: requests.Session | None = None,
        min_interval: float = 0.11,
        timeout: float = 30.0,
    ) -> None:
        if not user_agent or "@" not in user_agent:
            raise ValueError(
                "SEC EDGAR requires a User-Agent with a contact e-mail. "
                "Set SEC_USER_AGENT, e.g. 'Jane Doe jane.doe@example.com'."
            )
        self.session = session or requests.Session()
        self.session.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self.min_interval = min_interval
        self.timeout = timeout
        self._last_request = 0.0
        self._ticker_to_cik: dict[str, int] | None = None

    def _get(self, url: str) -> requests.Response:
        wait = self.min_interval - (time.monotonic() - self._last_request)
        if wait > 0:
            time.sleep(wait)
        response = self.session.get(url, timeout=self.timeout)
        self._last_request = time.monotonic()
        response.raise_for_status()
        return response

    def cik_for_ticker(self, ticker: str) -> int:
        if self._ticker_to_cik is None:
            rows = self._get(TICKERS_URL).json().values()
            self._ticker_to_cik = {row["ticker"].upper(): int(row["cik_str"]) for row in rows}
        try:
            return self._ticker_to_cik[ticker.upper()]
        except KeyError:
            raise LookupError(f"{ticker} is not in the SEC company ticker list") from None

    def recent_filings(self, ticker: str, forms: Sequence[str], limit: int) -> list[Filing]:
        cik = self.cik_for_ticker(ticker)
        recent = self._get(SUBMISSIONS_URL.format(cik=cik)).json()["filings"]["recent"]
        filings: list[Filing] = []
        rows = zip(
            recent["form"],
            recent["filingDate"],
            recent["accessionNumber"],
            recent["primaryDocument"],
            strict=True,
        )
        for form, filed, accession, document in rows:
            if form in forms and document:
                filings.append(
                    Filing(
                        ticker.upper(), cik, form, date.fromisoformat(filed), accession, document
                    )
                )
                if len(filings) >= limit:
                    break
        return filings

    def filing_text(self, filing: Filing) -> str:
        return html_to_text(self._get(filing.url).text)


def fetch_sec_filings(
    tickers: Iterable[str],
    user_agent: str | None,
    forms: Sequence[str] = ("10-K",),
    filings_per_ticker: int = 1,
    max_chars: int = 200_000,
    client: SecClient | None = None,
) -> list[Document]:
    client = client or SecClient(user_agent)
    documents: list[Document] = []
    for ticker in tickers:
        try:
            filings = client.recent_filings(ticker, forms, filings_per_ticker)
        except (requests.RequestException, LookupError, KeyError) as error:
            logger.warning("Skipping %s: %s", ticker, error)
            continue
        if not filings:
            logger.warning("No %s filings found for %s", "/".join(forms), ticker)
        for filing in filings:
            try:
                text = client.filing_text(filing)
            except requests.RequestException as error:
                logger.warning("Could not download %s: %s", filing.url, error)
                continue
            body = extract_sections(text, filing.form, max_chars)
            documents.append(
                make_document(body, ticker, filing.url, filing.form, filing.filing_date)
            )
    return documents
