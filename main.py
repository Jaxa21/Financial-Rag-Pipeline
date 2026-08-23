"""
Financial RAG & Structured Sentiment Pipeline
------------------------------------------------
End-to-end demo:

  1. Ingest    -> wczytanie dokumentów (lokalne pliki lub yfinance news)
  2. Index/RAG -> chunking + lokalne embeddingi + Chroma (darmowe)
  3. Retrieve  -> dla każdego tickera pobranie najtrafniejszych chunków
  4. Extract   -> LLM (gpt-4o-mini) zwraca ŚCISŁY JSON wg schematu Pydantic
  5. Analyze   -> Polars składa wyniki w tabelę + agregacje

Uruchomienie:
    python main.py --tickers AAPL TSLA NVDA
    python main.py --tickers AAPL TSLA NVDA --source local   (domyślnie)
    python main.py --tickers AAPL TSLA --source yfinance     (żywe newsy)
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from config import SAMPLE_DATA_DIR, RESULTS_CSV_PATH, CHROMA_PERSIST_DIR
from ingest import load_local_documents, fetch_yfinance_news
from vectorstore import build_vectorstore
from extract import build_extraction_chain, extract_insight_for_ticker
from analyze import insights_to_dataframe, summarize_by_ticker, save_dataframe


def parse_args():
    parser = argparse.ArgumentParser(description="Financial RAG & Structured Sentiment Pipeline")
    parser.add_argument(
        "--tickers", nargs="+", default=["AAPL", "TSLA", "NVDA"], help="Lista tickerów do analizy"
    )
    parser.add_argument(
        "--source",
        choices=["local", "yfinance"],
        default="local",
        help="'local' = pliki z sample_data/, 'yfinance' = darmowe newsy live",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    # 1) Ingest
    print(f"[1/5] Wczytywanie dokumentów (źródło: {args.source})...")
    if args.source == "local":
        documents = load_local_documents(SAMPLE_DATA_DIR)
    else:
        documents = fetch_yfinance_news(args.tickers)
    print(f"      -> wczytano {len(documents)} dokumentów")

    # 2) Index (RAG)
    print("[2/5] Chunking + lokalne embeddingi + budowa bazy Chroma...")
    vectorstore = build_vectorstore(documents, persist_directory=CHROMA_PERSIST_DIR)
    print("      -> baza wektorowa gotowa")

    # 3+4) Retrieve + Structured Extract per ticker
    print("[3/5][4/5] Retrieval + structured extraction (LLM) dla każdego tickera...")
    chain = build_extraction_chain()
    insights = []
    for ticker in args.tickers:
        print(f"      -> {ticker}...")
        insight = extract_insight_for_ticker(vectorstore, ticker, chain=chain)
        insights.append(insight)
        print(f"         sentiment={insight.sentiment_score:+.2f} ({insight.sentiment_label}) "
              f"| risk: {insight.key_risk_factor}")

    # 5) Analyze (Polars)
    print("[5/5] Składanie wyników w Polars DataFrame...")
    df = insights_to_dataframe(insights)
    save_dataframe(df, RESULTS_CSV_PATH)
    print(f"      -> zapisano: {RESULTS_CSV_PATH}")

    print("\n=== Tabela wyników ===")
    print(df)

    print("\n=== Agregacja: średni sentyment per ticker ===")
    print(summarize_by_ticker(df))


if __name__ == "__main__":
    main()
