from __future__ import annotations

from typing import Any

import pytest
import requests

from financial_rag.sec import (
    SUBMISSIONS_URL,
    TICKERS_URL,
    SecClient,
    extract_sections,
    fetch_sec_filings,
    html_to_text,
)

ANNUAL_REPORT = (
    "Table of Contents\n"
    "Item 1A. Risk Factors 10\n"
    "Item 1B. Unresolved Staff Comments 20\n"
    "Item 7. Management's Discussion and Analysis 30\n"
    "Item 7A. Quantitative and Qualitative Disclosures About Market Risk 40\n"
    "Item 8. Financial Statements 50\n"
    "Item 1. Business\n"
    "We design consumer devices. See Item 1A. Risk Factors for details.\n"
    "ITEM 1A.\nRISK FACTORS\n" + "Supply chain concentration is a material risk. " * 40 + "\n"
    "Item 1B. Unresolved Staff Comments\nNone.\n"
    "Item 7. Management’s Discussion and Analysis of Financial Condition\n"
    + "Revenue grew on services demand. "
    * 40
    + "\nItem 7A. Quantitative and Qualitative Disclosures About Market Risk\nRates.\n"
    "Item 8. Financial Statements\nBalance sheet.\n"
)
FILING_URL = "https://www.sec.gov/Archives/edgar/data/320193/000032019325000003/aapl-20250927.htm"


class FakeResponse:
    def __init__(self, payload: Any, status: int = 200) -> None:
        self.payload = payload
        self.status = status

    def raise_for_status(self) -> None:
        if self.status >= 400:
            raise requests.HTTPError(f"status {self.status}")

    def json(self) -> Any:
        return self.payload

    @property
    def text(self) -> str:
        return self.payload


class FakeSession:
    def __init__(self, routes: dict[str, Any]) -> None:
        self.routes = routes
        self.headers: dict[str, str] = {}
        self.requested: list[str] = []

    def get(self, url: str, timeout: float) -> FakeResponse:
        self.requested.append(url)
        if url not in self.routes:
            return FakeResponse(None, status=404)
        return FakeResponse(self.routes[url])


def make_client(routes: dict[str, Any]) -> SecClient:
    return SecClient("Test User test@example.com", session=FakeSession(routes), min_interval=0)


def test_client_requires_contact_email() -> None:
    with pytest.raises(ValueError, match="SEC_USER_AGENT"):
        SecClient("anonymous")


def test_html_to_text_drops_scripts_and_hidden_xbrl() -> None:
    html = (
        "<html><body><div style='display:none'><ix:header>HIDDEN FACTS</ix:header></div>"
        "<script>var x = 1;</script><p>Net&nbsp;sales   grew</p><p>Margins held</p></body></html>"
    )

    assert html_to_text(html) == "Net sales grew\nMargins held"


def test_sections_skip_table_of_contents_and_cross_references() -> None:
    text = extract_sections(ANNUAL_REPORT, "10-K", max_chars=100_000)

    assert text.startswith("Risk Factors\n\nITEM 1A.")
    assert "Supply chain concentration is a material risk." in text
    assert "Revenue grew on services demand." in text
    assert "We design consumer devices" not in text
    assert "Unresolved" not in text
    assert "Balance sheet" not in text


def test_sections_respect_character_budget() -> None:
    text = extract_sections(ANNUAL_REPORT, "10-K", max_chars=400)

    risk, mda = text.split("\n\nManagement's Discussion and Analysis\n\n")
    assert len(risk) <= len("Risk Factors\n\n") + 200
    assert len(mda) <= 200


def test_unknown_layout_falls_back_to_truncated_text() -> None:
    assert extract_sections("plain text " * 10, "10-K", max_chars=20) == "plain text plain tex"


def test_fetch_sec_filings_downloads_latest_annual_report() -> None:
    routes = {
        TICKERS_URL: {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}},
        SUBMISSIONS_URL.format(cik=320193): {
            "filings": {
                "recent": {
                    "form": ["8-K", "10-Q", "10-K", "10-K"],
                    "filingDate": ["2026-10-31", "2026-08-01", "2025-10-31", "2024-11-01"],
                    "accessionNumber": [
                        "0000320193-26-000001",
                        "0000320193-26-000002",
                        "0000320193-25-000003",
                        "0000320193-24-000004",
                    ],
                    "primaryDocument": ["a.htm", "b.htm", "aapl-20250927.htm", "c.htm"],
                }
            }
        },
        FILING_URL: "<html><body>"
        + "".join(f"<p>{line}</p>" for line in ANNUAL_REPORT.splitlines())
        + "</body></html>",
    }
    client = make_client(routes)

    documents = fetch_sec_filings(["AAPL", "ZZZZ"], None, forms=["10-K"], client=client)

    assert len(documents) == 1
    assert documents[0].metadata == {
        "ticker": "AAPL",
        "source": FILING_URL,
        "doc_type": "10-K",
        "published": "2025-10-31",
    }
    assert "Supply chain concentration" in documents[0].page_content
    assert client.session.headers["User-Agent"] == "Test User test@example.com"


def test_fetch_sec_filings_skips_failed_downloads() -> None:
    routes = {
        TICKERS_URL: {"0": {"cik_str": 1, "ticker": "TEST", "title": "Test"}},
        SUBMISSIONS_URL.format(cik=1): {
            "filings": {
                "recent": {
                    "form": ["10-K"],
                    "filingDate": ["2026-02-01"],
                    "accessionNumber": ["0000000001-26-000001"],
                    "primaryDocument": ["missing.htm"],
                }
            }
        },
    }

    assert fetch_sec_filings(["TEST"], None, client=make_client(routes)) == []
