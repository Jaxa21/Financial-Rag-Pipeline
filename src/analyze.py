"""
Ostatni etap pipeline'u: bierzemy listę obiektów FinancialInsight (wyplutych
przez LLM w ściśle zdefiniowanym formacie) i składamy je w Polars DataFrame,
gotowy do dalszej analizy ilościowej / eksportu.
"""

from pathlib import Path
import polars as pl

from schema import FinancialInsight


def insights_to_dataframe(insights: list[FinancialInsight]) -> pl.DataFrame:
    """Konwertuje listę wyników structured-output LLM na Polars DataFrame."""
    rows = [insight.model_dump() for insight in insights]
    return pl.DataFrame(rows)


def summarize_by_ticker(df: pl.DataFrame) -> pl.DataFrame:
    """Przykładowa agregacja: średni sentyment i liczba obserwacji per ticker."""
    return (
        df.group_by("ticker")
        .agg(
            pl.col("sentiment_score").mean().alias("avg_sentiment"),
            pl.col("sentiment_score").count().alias("n_documents"),
            pl.col("confidence").mean().alias("avg_confidence"),
        )
        .sort("avg_sentiment", descending=True)
    )


def save_dataframe(df: pl.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.write_csv(path)
