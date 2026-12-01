from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest

from financial_rag.evaluation import evaluate_predictions, load_dataset, run_evaluation

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "eval" / "sentiment_eval.csv"


def test_metrics_match_hand_computed_values() -> None:
    report = evaluate_predictions(
        "toy",
        ["positive", "positive", "negative", "neutral"],
        ["positive", "negative", "negative", "neutral"],
    )
    per_class = {row["label"]: row for row in report.per_class.iter_rows(named=True)}

    assert report.accuracy == 0.75
    assert report.macro_f1 == pytest.approx(0.778, abs=1e-3)
    assert per_class["positive"]["precision"] == 1.0
    assert per_class["positive"]["recall"] == 0.5
    assert per_class["negative"]["precision"] == 0.5
    assert report.confusion.filter(pl.col("true") == "positive").row(0, named=True) == {
        "true": "positive",
        "negative": 1,
        "neutral": 0,
        "positive": 1,
    }


def test_metrics_reject_mismatched_inputs() -> None:
    with pytest.raises(ValueError):
        evaluate_predictions("bad", ["positive"], [])


def test_bundled_dataset_is_balanced() -> None:
    counts = dict(load_dataset(DATASET).group_by("label").len().iter_rows())

    assert counts == {"negative": 15, "neutral": 15, "positive": 15}


def test_dataset_with_unknown_labels_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("text,label\nSales rose,bullish\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unknown labels"):
        load_dataset(path)


def test_run_evaluation_writes_predictions_and_summary(tmp_path: Path) -> None:
    def always_neutral(texts: Sequence[str]) -> list[str]:
        return ["neutral"] * len(texts)

    reports = run_evaluation(DATASET, {"baseline": always_neutral}, tmp_path)

    assert reports[0].accuracy == pytest.approx(1 / 3, abs=1e-3)
    assert "baseline_pred" in pl.read_csv(tmp_path / "eval_predictions.csv").columns
    assert pl.read_csv(tmp_path / "eval_summary.csv")["model"].to_list() == ["baseline"]
