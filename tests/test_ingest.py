from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from financial_rag.ingest import (
    fetch_yfinance_news,
    load_local_documents,
    parse_news_item,
    parse_published,
)
from tests.conftest import SAMPLE_DATA


def test_local_documents_get_ticker_date_and_type_from_file_name() -> None:
    documents = load_local_documents(SAMPLE_DATA)
    by_source = {doc.metadata["source"]: doc.metadata for doc in documents}

    assert {meta["ticker"] for meta in by_source.values()} == {"AAPL", "TSLA", "NVDA"}
    assert by_source["AAPL_2026-07-30_earnings_call.txt"] == {
        "ticker": "AAPL",
        "source": "AAPL_2026-07-30_earnings_call.txt",
        "doc_type": "earnings_call",
        "published": "2026-07-30",
    }


def test_local_documents_accept_undated_names_and_skip_invalid_ones(tmp_path: Path) -> None:
    (tmp_path / "msft_note.txt").write_text("Microsoft text", encoding="utf-8")
    (tmp_path / "README.txt").write_text("not a document", encoding="utf-8")
    (tmp_path / "IBM_2026-01-02_news.txt").write_text("   ", encoding="utf-8")

    documents = load_local_documents(tmp_path)

    assert len(documents) == 1
    assert documents[0].metadata == {
        "ticker": "MSFT",
        "source": "msft_note.txt",
        "doc_type": "note",
        "published": "",
    }


def test_local_documents_raise_when_folder_has_no_documents(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_local_documents(tmp_path)


def test_news_item_in_current_yfinance_format() -> None:
    item = {
        "id": "abc",
        "content": {
            "title": "Apple beats estimates",
            "summary": "Revenue rose on strong services demand.",
            "pubDate": "2026-08-01T12:30:00Z",
            "canonicalUrl": {"url": "https://example.com/apple"},
        },
    }

    document = parse_news_item(item, "aapl")

    assert document is not None
    assert (
        document.page_content == "Apple beats estimates\n\nRevenue rose on strong services demand."
    )
    assert document.metadata == {
        "ticker": "AAPL",
        "source": "https://example.com/apple",
        "doc_type": "news",
        "published": "2026-08-01",
    }


def test_news_item_in_legacy_yfinance_format() -> None:
    item = {
        "title": "Tesla cuts prices",
        "link": "https://example.com/tesla",
        "providerPublishTime": 1767225600,
    }

    document = parse_news_item(item, "TSLA")

    assert document is not None
    assert document.page_content == "Tesla cuts prices"
    assert document.metadata["source"] == "https://example.com/tesla"
    assert document.metadata["published"] == "2026-01-01"


def test_news_item_without_text_is_skipped() -> None:
    assert parse_news_item({"id": "x", "content": {"title": "", "summary": None}}, "AAPL") is None


@pytest.mark.parametrize("value", [None, "", "not a date", 10**20])
def test_unparseable_publish_dates_become_none(value: object) -> None:
    assert parse_published(value) is None


def test_fetch_news_limits_items_and_survives_failing_tickers() -> None:
    news = [{"id": str(i), "content": {"title": f"Headline {i}"}} for i in range(4)]

    def factory(ticker: str) -> SimpleNamespace:
        if ticker == "FAIL":
            raise ConnectionError("rate limited")
        return SimpleNamespace(news=news)

    documents = fetch_yfinance_news(
        ["NVDA", "FAIL"], max_items_per_ticker=2, ticker_factory=factory
    )

    assert [doc.page_content for doc in documents] == ["Headline 0", "Headline 1"]
    assert {doc.metadata["ticker"] for doc in documents} == {"NVDA"}
