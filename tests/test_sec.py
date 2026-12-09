from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import pytest

from financial_rag.sec import combine_sections, fetch_sec_filings

USER_AGENT = "Test User test@example.com"


@dataclass
class FakeReport:
    items: dict[str, str]

    def get(self, item: str) -> str | None:
        return self.items.get(item)


@dataclass
class FakeFiling:
    form: str
    filing_date: str
    items: dict[str, str]
    filing_url: str = "https://www.sec.gov/Archives/edgar/data/1/0001/doc.htm"

    def obj(self) -> FakeReport:
        return FakeReport(self.items)


@dataclass
class FakeFilings:
    filings: list[FakeFiling]

    def head(self, n: int) -> list[FakeFiling]:
        return self.filings[:n]


@dataclass
class FakeCompany:
    filings: list[FakeFiling]
    requests: list[dict] = field(default_factory=list)

    def get_filings(self, **kwargs: object) -> FakeFilings:
        self.requests.append(kwargs)
        return FakeFilings(self.filings)


ANNUAL = FakeFiling(
    form="10-K",
    filing_date="2026-11-03",
    items={"Item 1A": "  Supply chain risk.  ", "Item 7": "Revenue grew.", "Item 8": "Tables."},
)


def test_sections_are_labelled_and_other_items_ignored() -> None:
    text = combine_sections(FakeReport(ANNUAL.items), "10-K", max_chars=1_000)

    assert text == (
        "Risk Factors\n\nSupply chain risk.\n\n"
        "Management's Discussion and Analysis\n\nRevenue grew."
    )


def test_quarterly_reports_use_part_qualified_items() -> None:
    report = FakeReport({"Part I, Item 2": "Margins improved.", "Part II, Item 1A": "No change."})

    text = combine_sections(report, "10-Q", max_chars=1_000)

    assert text.startswith("Management's Discussion and Analysis\n\nMargins improved.")
    assert text.endswith("Risk Factors\n\nNo change.")


def test_character_budget_is_split_between_sections() -> None:
    report = FakeReport({"Item 1A": "x" * 500, "Item 7": "z" * 500})

    text = combine_sections(report, "10-K", max_chars=200)

    assert text.count("x") == 100
    assert text.count("z") == 100


def test_filings_become_documents_with_metadata() -> None:
    company = FakeCompany([ANNUAL, FakeFiling("10-K", "2025-10-31", {"Item 1A": "Older."})])

    documents = fetch_sec_filings(["AAPL"], USER_AGENT, company_factory=lambda ticker: company)

    assert len(documents) == 1
    assert documents[0].metadata == {
        "ticker": "AAPL",
        "source": ANNUAL.filing_url,
        "doc_type": "10-K",
        "published": date(2026, 11, 3).isoformat(),
    }
    assert company.requests == [{"form": ["10-K"], "amendments": False}]


def test_failing_tickers_and_empty_filings_are_skipped() -> None:
    def factory(ticker: str) -> FakeCompany:
        if ticker == "ZZZZ":
            raise ValueError("unknown ticker")
        return FakeCompany([FakeFiling("10-K", "2026-02-01", {"Item 8": "Tables only."})])

    assert fetch_sec_filings(["ZZZZ", "TEST"], USER_AGENT, company_factory=factory) == []


def test_contact_email_is_required() -> None:
    with pytest.raises(ValueError, match="SEC_USER_AGENT"):
        fetch_sec_filings(["AAPL"], "anonymous", company_factory=lambda ticker: None)
