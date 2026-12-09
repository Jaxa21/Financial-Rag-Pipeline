from __future__ import annotations

from datetime import date
from pathlib import Path

import polars as pl
import pytest

from financial_rag.analyze import (
    INSIGHT_SCHEMA,
    insights_to_dataframe,
    rank_risks,
    save_tables,
    sentiment_timeseries,
    summarize_by_ticker,
)
from tests.conftest import make_insight


@pytest.fixture
def insights() -> pl.DataFrame:
    return insights_to_dataframe(
        [
            make_insight("AAPL", 0.5, confidence=1.0, published=date(2026, 8, 3), risk="tariffs"),
            make_insight(
                "AAPL",
                -0.1,
                confidence=0.5,
                published=date(2026, 8, 12),
                grounded=False,
                risk="app store rules",
            ),
            make_insight(
                "TSLA", -0.6, confidence=0.9, published=date(2026, 8, 4), risk="price war"
            ),
            make_insight("TSLA", -0.2, confidence=0.7, published=None, risk="credits"),
            make_insight("NVDA", 0.4, confidence=0.8, published=date(2026, 8, 5), risk="exports"),
        ]
    )


def test_dataframe_has_a_stable_schema_even_when_empty() -> None:
    assert dict(insights_to_dataframe([]).schema) == INSIGHT_SCHEMA


def test_schema_lists_every_insight_field() -> None:
    assert set(INSIGHT_SCHEMA) == set(make_insight("AAPL", 0.1).model_dump())


def test_summary_aggregates_documents_per_ticker(insights: pl.DataFrame) -> None:
    summary = summarize_by_ticker(insights)
    aapl = summary.filter(pl.col("ticker") == "AAPL").row(0, named=True)

    assert summary["ticker"].to_list() == ["NVDA", "AAPL", "TSLA"]
    assert aapl["n_documents"] == 2
    assert aapl["avg_sentiment"] == pytest.approx(0.2)
    assert aapl["weighted_sentiment"] == pytest.approx(0.3)
    assert aapl["min_sentiment"] == pytest.approx(-0.1)
    assert aapl["grounded_share"] == pytest.approx(0.5)
    assert aapl["latest_document"] == date(2026, 8, 12)


def test_summary_handles_zero_confidence() -> None:
    summary = summarize_by_ticker(insights_to_dataframe([make_insight("AAPL", 0.5, confidence=0)]))

    assert summary["weighted_sentiment"].to_list() == [None]


def test_risk_ranking_starts_with_the_most_negative_document(insights: pl.DataFrame) -> None:
    ranking = rank_risks(insights)

    assert ranking.select("rank", "ticker", "key_risk_factor").rows() == [
        (1, "TSLA", "price war"),
        (2, "AAPL", "app store rules"),
        (3, "NVDA", "exports"),
    ]


def test_timeseries_groups_documents_by_week(insights: pl.DataFrame) -> None:
    series = sentiment_timeseries(insights)

    assert series.filter(pl.col("ticker") == "AAPL").select("period", "n_documents").rows() == [
        (date(2026, 8, 3), 1),
        (date(2026, 8, 10), 1),
    ]
    assert series.filter(pl.col("ticker") == "TSLA").height == 1


def test_tables_are_written_as_csv(insights: pl.DataFrame, tmp_path: Path) -> None:
    paths = save_tables({"insights": insights, "summary": summarize_by_ticker(insights)}, tmp_path)

    assert [path.name for path in paths] == ["insights.csv", "summary.csv"]
    assert pl.read_csv(paths[0]).height == insights.height
