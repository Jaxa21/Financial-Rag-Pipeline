from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest

from financial_rag.evaluation import (
    SentenceScores,
    evaluate_predictions,
    load_dataset,
    make_batch_classifier,
    run_evaluation,
)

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


class ScoresChain:
    def __init__(self, short_first: bool = False) -> None:
        self.calls: list[dict] = []
        self.short_first = short_first

    def invoke(self, inputs: dict) -> SentenceScores:
        self.calls.append(inputs)
        count = inputs["count"]
        if self.short_first and len(self.calls) == 1:
            count -= 1
        return SentenceScores(scores=[0.5, -0.5, 0.0][:1] * count)


def test_batch_classifier_sends_several_sentences_per_request() -> None:
    chain = ScoresChain()
    classify = make_batch_classifier(chain, batch_size=15)

    labels = classify([f"sentence {i}" for i in range(45)])

    assert len(chain.calls) == 3
    assert chain.calls[0]["sentences"].startswith("1. sentence 0\n2. sentence 1")
    assert labels == ["positive"] * 45


def test_batch_classifier_retries_when_a_score_is_missing() -> None:
    chain = ScoresChain(short_first=True)

    labels = make_batch_classifier(chain, batch_size=4)(["a", "b", "c"])

    assert len(chain.calls) == 2
    assert len(labels) == 3


def test_batch_classifier_gives_up_after_repeated_mismatches() -> None:
    class AlwaysShort(ScoresChain):
        def invoke(self, inputs: dict) -> SentenceScores:
            self.calls.append(inputs)
            return SentenceScores(scores=[])

    with pytest.raises(ValueError, match="did not return"):
        make_batch_classifier(AlwaysShort(), batch_size=2, attempts=2)(["a", "b"])
