from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path

import polars as pl
import polars.selectors as cs

from financial_rag.schema import FinancialInsight

INSIGHT_SCHEMA: dict[str, pl.DataType] = {
    "ticker": pl.String(),
    "source": pl.String(),
    "doc_type": pl.String(),
    "published": pl.Date(),
    "company_name": pl.String(),
    "sentiment_score": pl.Float64(),
    "sentiment_label": pl.String(),
    "key_risk_factor": pl.String(),
    "evidence": pl.String(),
    "evidence_grounded": pl.Boolean(),
    "confidence": pl.Float64(),
    "n_chunks": pl.Int64(),
    "model": pl.String(),
}


def insights_to_dataframe(insights: Iterable[FinancialInsight]) -> pl.DataFrame:
    rows = [insight.model_dump() for insight in insights]
    return pl.DataFrame(rows, schema=INSIGHT_SCHEMA)


def summarize_by_ticker(df: pl.DataFrame) -> pl.DataFrame:
    weight = pl.col("confidence").sum()
    return (
        df.group_by("ticker")
        .agg(
            pl.len().alias("n_documents"),
            pl.col("sentiment_score").mean().alias("avg_sentiment"),
            pl.when(weight > 0)
            .then((pl.col("sentiment_score") * pl.col("confidence")).sum() / weight)
            .otherwise(None)
            .alias("weighted_sentiment"),
            pl.col("sentiment_score").min().alias("min_sentiment"),
            pl.col("sentiment_score").max().alias("max_sentiment"),
            pl.col("confidence").mean().alias("avg_confidence"),
            pl.col("evidence_grounded").mean().alias("grounded_share"),
            pl.col("published").max().alias("latest_document"),
        )
        .with_columns(cs.float().round(3))
        .sort("weighted_sentiment", descending=True, nulls_last=True)
    )


def rank_risks(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.sort(["sentiment_score", "confidence"], descending=[False, True])
        .group_by("ticker", maintain_order=True)
        .first()
        .select(
            pl.int_range(1, pl.len() + 1).alias("rank"),
            "ticker",
            "sentiment_score",
            "key_risk_factor",
            "evidence",
            "evidence_grounded",
            "doc_type",
            "published",
            "source",
        )
    )


def sentiment_timeseries(df: pl.DataFrame, every: str = "1w") -> pl.DataFrame:
    return (
        df.drop_nulls("published")
        .with_columns(pl.col("published").dt.truncate(every).alias("period"))
        .group_by("ticker", "period")
        .agg(
            pl.len().alias("n_documents"),
            pl.col("sentiment_score").mean().round(3).alias("avg_sentiment"),
        )
        .sort("ticker", "period")
    )


def save_tables(tables: Mapping[str, pl.DataFrame], output_dir: Path) -> list[Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, table in tables.items():
        path = output_dir / f"{name}.csv"
        table.write_csv(path)
        paths.append(path)
    return paths
