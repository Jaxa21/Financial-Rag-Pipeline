from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

import polars as pl
from dotenv import load_dotenv
from langchain_core.documents import Document

from financial_rag.analyze import (
    insights_to_dataframe,
    rank_risks,
    save_tables,
    sentiment_timeseries,
    summarize_by_ticker,
)
from financial_rag.cache import JsonCache
from financial_rag.config import Settings
from financial_rag.evaluation import (
    build_finbert_classifier,
    build_llm_classifier,
    format_comparison,
    format_report,
    run_evaluation,
)
from financial_rag.extract import InsightExtractor, build_extraction_chain
from financial_rag.ingest import fetch_yfinance_news, load_local_documents
from financial_rag.schema import DocumentAssessment
from financial_rag.sec import fetch_sec_filings
from financial_rag.vectorstore import build_vectorstore, get_embedding_model

logger = logging.getLogger("financial_rag")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="financial-rag",
        description="Turn financial filings and news into structured, grounded sentiment data.",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="enable debug logging")
    commands = parser.add_subparsers(dest="command", required=True)

    run = commands.add_parser("run", help="ingest, index, extract and aggregate")
    run.add_argument("--tickers", nargs="+", type=str.upper, default=["AAPL", "TSLA", "NVDA"])
    run.add_argument("--source", choices=["local", "yfinance", "sec"], default="local")
    run.add_argument("--data-dir", type=Path, help="folder with local .txt documents")
    run.add_argument("--max-news", type=int, default=5, help="news items per ticker (yfinance)")
    run.add_argument("--forms", nargs="+", choices=["10-K", "10-Q"], default=["10-K"])
    run.add_argument("--filings", type=int, default=1, help="filings per ticker (sec)")
    run.add_argument("--output-dir", type=Path)
    run.add_argument("--no-cache", action="store_true", help="always call the LLM")

    evaluate = commands.add_parser("eval", help="score sentiment against a labelled dataset")
    evaluate.add_argument("--dataset", type=Path, default=Path("eval/sentiment_eval.csv"))
    evaluate.add_argument(
        "--models", nargs="+", choices=["llm", "finbert"], default=["llm", "finbert"]
    )
    evaluate.add_argument("--batch-size", type=int, default=15, help="sentences per LLM request")
    evaluate.add_argument("--resamples", type=int, default=2000, help="bootstrap resamples")
    evaluate.add_argument("--seed", type=int, default=13)
    evaluate.add_argument("--output-dir", type=Path)

    serve = commands.add_parser("serve", help="start the HTTP API")
    serve.add_argument("--host", default="127.0.0.1")
    serve.add_argument("--port", type=int, default=8000)
    return parser


def load_documents(args: argparse.Namespace, settings: Settings) -> list[Document]:
    if args.source == "yfinance":
        return fetch_yfinance_news(args.tickers, args.max_news)
    if args.source == "sec":
        return fetch_sec_filings(
            args.tickers,
            settings.sec_user_agent,
            forms=args.forms,
            filings_per_ticker=args.filings,
            max_chars=settings.sec_max_chars,
        )
    return load_local_documents(args.data_dir or settings.sample_data_dir)


def print_table(title: str, table: pl.DataFrame) -> None:
    with pl.Config(tbl_rows=50, tbl_cols=20, fmt_str_lengths=60, tbl_width_chars=200):
        print(f"\n=== {title} ===")
        print(table)


def run_pipeline(args: argparse.Namespace, settings: Settings) -> int:
    documents = [
        doc for doc in load_documents(args, settings) if doc.metadata["ticker"] in args.tickers
    ]
    missing = sorted(set(args.tickers) - {doc.metadata["ticker"] for doc in documents})
    if missing:
        logger.warning("No documents for %s, skipping", ", ".join(missing))
    if not documents:
        logger.error("Nothing to analyse")
        return 1
    logger.info("Loaded %d documents from %s", len(documents), args.source)
    logger.info("Using %s model %s", settings.llm_provider, settings.llm_model)

    chain = build_extraction_chain(settings)
    store = build_vectorstore(documents, get_embedding_model(settings.embedding_model), settings)
    cache = None if args.no_cache else JsonCache(settings.cache_dir, DocumentAssessment)
    result = InsightExtractor(store, chain, settings, cache).extract_many(documents)
    if not result.insights:
        logger.error("All %d extractions failed", len(result.failures))
        return 1

    insights = insights_to_dataframe(result.insights)
    tables = {
        "insights": insights,
        "summary": summarize_by_ticker(insights),
        "risk_ranking": rank_risks(insights),
        "timeseries": sentiment_timeseries(insights),
    }
    paths = save_tables(tables, settings.output_dir)
    print_table(
        "Insights",
        insights.select(
            "ticker",
            "doc_type",
            "published",
            "sentiment_score",
            "sentiment_label",
            "key_risk_factor",
            "evidence_grounded",
            "confidence",
        ),
    )
    print_table("Summary by ticker", tables["summary"])
    print_table("Risk ranking", tables["risk_ranking"].drop("evidence", "source"))
    logger.info("Saved %s", ", ".join(str(path) for path in paths))
    if result.failures:
        logger.warning("%d of %d documents failed", len(result.failures), len(documents))
    return 0


def run_eval(args: argparse.Namespace, settings: Settings) -> int:
    factories = {
        "llm": lambda: build_llm_classifier(settings, args.batch_size, args.seed),
        "finbert": build_finbert_classifier,
    }
    classifiers = {name: factories[name]() for name in args.models}
    run = run_evaluation(args.dataset, classifiers, settings.output_dir, args.resamples, args.seed)
    for report in run.reports:
        print()
        print(format_report(report))
    for comparison in run.comparisons:
        print()
        print(format_comparison(comparison))
    return 0


def run_server(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("financial_rag.api:create_app", factory=True, host=args.host, port=args.port)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    load_dotenv()
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logger.setLevel(logging.DEBUG if args.verbose else logging.INFO)
    if args.command == "serve":
        return run_server(args)
    settings = Settings.from_env(output_dir=args.output_dir)
    try:
        if args.command == "eval":
            return run_eval(args, settings)
        return run_pipeline(args, settings)
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        logger.error("%s", error)
        return 1
