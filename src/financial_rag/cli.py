from __future__ import annotations

import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from enum import StrEnum
from pathlib import Path
from typing import Annotated

import polars as pl
import typer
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
    DEFAULT_BATCH_SIZE,
    DEFAULT_RESAMPLES,
    DEFAULT_SEED,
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

DEFAULT_TICKERS = ("AAPL", "TSLA", "NVDA")
INSIGHT_COLUMNS = (
    "ticker",
    "doc_type",
    "published",
    "sentiment_score",
    "sentiment_label",
    "key_risk_factor",
    "evidence_grounded",
    "confidence",
)


class Source(StrEnum):
    LOCAL = "local"
    YFINANCE = "yfinance"
    SEC = "sec"


class Form(StrEnum):
    ANNUAL = "10-K"
    QUARTERLY = "10-Q"


class EvalModel(StrEnum):
    LLM = "llm"
    FINBERT = "finbert"


OutputDir = Annotated[Path | None, typer.Option(help="Folder for CSV files and the LLM cache.")]

app = typer.Typer(
    help="Turn financial filings and news into structured, grounded sentiment data.",
    no_args_is_help=True,
    add_completion=False,
    pretty_exceptions_enable=False,
)


@app.callback()
def configure(
    verbose: Annotated[bool, typer.Option("--verbose", "-v", help="Enable debug logging.")] = False,
) -> None:
    load_dotenv()
    logging.basicConfig(
        level=logging.WARNING,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    logger.setLevel(logging.DEBUG if verbose else logging.INFO)


@contextmanager
def exit_on_error() -> Iterator[None]:
    try:
        yield
    except typer.Exit:
        raise
    except (RuntimeError, ValueError, FileNotFoundError) as error:
        logger.error("%s", error)
        raise typer.Exit(1) from error


def load_documents(
    source: str,
    tickers: Sequence[str],
    settings: Settings,
    data_dir: Path | None,
    max_news: int,
    forms: Sequence[str],
    filings: int,
) -> list[Document]:
    if source == Source.YFINANCE:
        return fetch_yfinance_news(tickers, max_news)
    if source == Source.SEC:
        return fetch_sec_filings(
            tickers,
            settings.sec_user_agent,
            forms=forms,
            filings_per_ticker=filings,
            max_chars=settings.sec_max_chars,
        )
    return load_local_documents(data_dir or settings.sample_data_dir)


def print_table(title: str, table: pl.DataFrame) -> None:
    with pl.Config(tbl_rows=50, tbl_cols=20, fmt_str_lengths=60, tbl_width_chars=200):
        print(f"\n=== {title} ===")
        print(table)


@app.command(help="Ingest, index, extract and aggregate documents for the given tickers.")
def run(
    tickers: Annotated[
        list[str] | None, typer.Argument(help="Tickers to analyse (default: AAPL, TSLA and NVDA).")
    ] = None,
    source: Annotated[Source, typer.Option()] = Source.LOCAL,
    data_dir: Annotated[Path | None, typer.Option(help="Folder with local .txt documents.")] = None,
    max_news: Annotated[int, typer.Option(help="News items per ticker (yfinance).")] = 5,
    form: Annotated[
        list[Form] | None,
        typer.Option(help="SEC form to fetch, repeat for more (default: 10-K)."),
    ] = None,
    filings: Annotated[int, typer.Option(help="Filings per ticker (sec).")] = 1,
    output_dir: OutputDir = None,
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Always call the LLM.")] = False,
) -> None:
    wanted = [ticker.upper() for ticker in tickers or DEFAULT_TICKERS]
    settings = Settings.from_env(output_dir=output_dir)
    with exit_on_error():
        forms = [str(item) for item in form or [Form.ANNUAL]]
        loaded = load_documents(source, wanted, settings, data_dir, max_news, forms, filings)
        documents = [doc for doc in loaded if doc.metadata["ticker"] in wanted]
        missing = sorted(set(wanted) - {doc.metadata["ticker"] for doc in documents})
        if missing:
            logger.warning("No documents for %s, skipping", ", ".join(missing))
        if not documents:
            logger.error("Nothing to analyse")
            raise typer.Exit(1)
        logger.info("Loaded %d documents from %s", len(documents), source)
        logger.info("Using %s model %s", settings.llm_provider, settings.llm_model)

        chain = build_extraction_chain(settings)
        embeddings = get_embedding_model(settings.embedding_model)
        store = build_vectorstore(documents, embeddings, settings)
        cache = None if no_cache else JsonCache(settings.cache_dir, DocumentAssessment)
        result = InsightExtractor(store, chain, settings, cache).extract_many(documents)
    if not result.insights:
        logger.error("All %d extractions failed", len(result.failures))
        raise typer.Exit(1)

    insights = insights_to_dataframe(result.insights)
    tables = {
        "insights": insights,
        "summary": summarize_by_ticker(insights),
        "risk_ranking": rank_risks(insights),
        "timeseries": sentiment_timeseries(insights),
    }
    paths = save_tables(tables, settings.output_dir)
    print_table("Insights", insights.select(INSIGHT_COLUMNS))
    print_table("Summary by ticker", tables["summary"])
    print_table("Risk ranking", tables["risk_ranking"].drop("evidence", "source"))
    logger.info("Saved %s", ", ".join(str(path) for path in paths))
    if result.failures:
        logger.warning("%d of %d documents failed", len(result.failures), len(documents))


@app.command("eval", help="Score sentiment against a labelled dataset.")
def evaluate(
    dataset: Annotated[Path, typer.Option()] = Path("eval/sentiment_eval.csv"),
    model: Annotated[
        list[EvalModel] | None,
        typer.Option(help="Model to evaluate, repeat for more (default: llm and finbert)."),
    ] = None,
    batch_size: Annotated[int, typer.Option(help="Sentences per LLM request.")] = (
        DEFAULT_BATCH_SIZE
    ),
    resamples: Annotated[int, typer.Option(help="Bootstrap resamples.")] = DEFAULT_RESAMPLES,
    seed: Annotated[int, typer.Option()] = DEFAULT_SEED,
    output_dir: OutputDir = None,
) -> None:
    settings = Settings.from_env(output_dir=output_dir)
    factories = {
        EvalModel.LLM: lambda: build_llm_classifier(settings, batch_size, seed),
        EvalModel.FINBERT: build_finbert_classifier,
    }
    with exit_on_error():
        classifiers = {str(name): factories[name]() for name in model or list(EvalModel)}
        result = run_evaluation(dataset, classifiers, settings.output_dir, resamples, seed)
    for report in result.reports:
        print()
        print(format_report(report))
    for comparison in result.comparisons:
        print()
        print(format_comparison(comparison))


@app.command(help="Start the HTTP API.")
def serve(
    host: Annotated[str, typer.Option()] = "127.0.0.1",
    port: Annotated[int, typer.Option()] = 8000,
) -> None:
    import uvicorn

    uvicorn.run("financial_rag.api:create_app", factory=True, host=host, port=port)
