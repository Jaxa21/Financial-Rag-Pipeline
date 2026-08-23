"""
Warstwa ingestu danych.

Dwa źródła danych "out of the box":
1. load_local_documents()  -> pliki .txt z sample_data/ (transkrypcje, artykuły)
2. fetch_yfinance_news()   -> darmowe metadane newsów (tytuł + streszczenie)
   przez yfinance, bez potrzeby klucza API. Świetne do rozszerzenia projektu
   o żywe dane rynkowe.

Obie funkcje zwracają listę LangChainowych `Document`, gotową do dalszego
chunkowania w vectorstore.py.
"""

from pathlib import Path
from langchain_core.documents import Document


def load_local_documents(data_dir: Path) -> list[Document]:
    """Wczytuje wszystkie pliki .txt z podanego katalogu jako dokumenty.

    Ticker jest odgadywany z nazwy pliku (konwencja: TICKER_cokolwiek.txt),
    co pozwala później filtrować / grupować wyniki w Polars.
    """
    documents: list[Document] = []
    for file_path in sorted(Path(data_dir).glob("*.txt")):
        text = file_path.read_text(encoding="utf-8")
        ticker_guess = file_path.stem.split("_")[0].upper()
        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": file_path.name,
                    "ticker": ticker_guess,
                },
            )
        )
    if not documents:
        raise FileNotFoundError(
            f"Nie znaleziono żadnych plików .txt w {data_dir}. "
            "Dodaj przykładowe dokumenty lub użyj fetch_yfinance_news()."
        )
    return documents


def fetch_yfinance_news(tickers: list[str], max_items_per_ticker: int = 5) -> list[Document]:
    """Pobiera darmowe nagłówki + streszczenia newsów dla podanych tickerów przez yfinance.

    Uwaga: yfinance zwraca metadane artykułu (tytuł, streszczenie, link), a nie
    zawsze pełną treść (część serwisów blokuje scraping pełnego artykułu za
    paywallem). Do demo i do wstępnej analizy sentymentu to zwykle wystarcza;
    jeśli chcesz pełne treści, podmień tę funkcję na wywołanie płatnego API
    (np. NewsAPI, Alpha Vantage News Sentiment, Polygon.io).
    """
    import yfinance as yf  # import lokalny, żeby moduł dało się zaimportować bez tej zależności

    documents: list[Document] = []
    for ticker in tickers:
        news_items = yf.Ticker(ticker).news or []
        for item in news_items[:max_items_per_ticker]:
            title = item.get("title", "")
            summary = item.get("summary", "") or item.get("description", "")
            content = f"Headline: {title}\n\n{summary}".strip()
            if not content:
                continue
            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": item.get("link", "yfinance"),
                        "ticker": ticker.upper(),
                    },
                )
            )
    return documents


if __name__ == "__main__":
    from config import SAMPLE_DATA_DIR

    docs = load_local_documents(SAMPLE_DATA_DIR)
    for d in docs:
        print(f"[{d.metadata['ticker']}] {d.metadata['source']} - {len(d.page_content)} znaków")
