from __future__ import annotations

import logging
import re
from collections.abc import Callable, Iterable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

logger = logging.getLogger(__name__)

LOCAL_NAME_PATTERN = re.compile(
    r"^(?P<ticker>[A-Za-z][A-Za-z.\-]*)_(?:(?P<published>\d{4}-\d{2}-\d{2})_)?(?P<doc_type>\w+)$"
)


def make_document(
    text: str, ticker: str, source: str, doc_type: str, published: date | None
) -> Document:
    return Document(
        page_content=text,
        metadata={
            "ticker": ticker.upper(),
            "source": source,
            "doc_type": doc_type,
            "published": published.isoformat() if published else "",
        },
    )


def load_local_documents(data_dir: Path) -> list[Document]:
    documents: list[Document] = []
    for path in sorted(Path(data_dir).glob("*.txt")):
        match = LOCAL_NAME_PATTERN.match(path.stem)
        if match is None:
            logger.warning("Skipping %s: expected TICKER[_YYYY-MM-DD]_type.txt", path.name)
            continue
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            logger.warning("Skipping %s: file is empty", path.name)
            continue
        published = date.fromisoformat(match["published"]) if match["published"] else None
        documents.append(
            make_document(text, match["ticker"], path.name, match["doc_type"], published)
        )
    if not documents:
        raise FileNotFoundError(f"No usable .txt documents found in {data_dir}")
    return documents


def parse_published(value: Any) -> date | None:
    if value is None or value == "":
        return None
    try:
        if isinstance(value, int | float):
            return datetime.fromtimestamp(value, tz=UTC).date()
        return datetime.fromisoformat(str(value).replace("Z", "+00:00")).date()
    except (ValueError, OverflowError, OSError):
        return None


def _url_from(value: Any) -> str | None:
    if isinstance(value, dict):
        return value.get("url") or None
    if isinstance(value, str) and value:
        return value
    return None


def parse_news_item(item: dict[str, Any], ticker: str) -> Document | None:
    content = item["content"] if isinstance(item.get("content"), dict) else item
    title = (content.get("title") or "").strip()
    summary = (content.get("summary") or content.get("description") or "").strip()
    if not title and not summary:
        return None
    source = (
        _url_from(content.get("canonicalUrl"))
        or _url_from(content.get("clickThroughUrl"))
        or _url_from(content.get("link"))
        or f"yfinance:{item.get('id') or content.get('uuid') or title}"
    )
    published = parse_published(
        content.get("pubDate") or content.get("displayTime") or content.get("providerPublishTime")
    )
    text = "\n\n".join(part for part in (title, summary) if part)
    return make_document(text, ticker, source, "news", published)


def fetch_yfinance_news(
    tickers: Iterable[str],
    max_items_per_ticker: int = 5,
    ticker_factory: Callable[[str], Any] | None = None,
) -> list[Document]:
    if ticker_factory is None:
        import yfinance

        ticker_factory = yfinance.Ticker
    documents: list[Document] = []
    for ticker in tickers:
        try:
            items = ticker_factory(ticker).news or []
        except Exception as error:
            logger.warning("Could not fetch news for %s: %s", ticker, error)
            continue
        parsed = [doc for doc in (parse_news_item(item, ticker) for item in items) if doc]
        if not parsed:
            logger.warning("yfinance returned no usable news for %s", ticker)
        documents.extend(parsed[:max_items_per_ticker])
    return documents
