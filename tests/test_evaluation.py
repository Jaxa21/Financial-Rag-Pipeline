from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import polars as pl
import pytest
from sklearn.metrics import accuracy_score

from financial_rag.evaluation import (
    Estimate,
    SentenceScores,
    accuracy_estimate,
    bootstrap_interval,
    compare_models,
    evaluate_predictions,
    load_dataset,
    macro_f1_score,
    make_batch_classifier,
    paired_bootstrap_difference,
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

    assert report.accuracy.value == 0.75
    assert report.macro_f1.value == pytest.approx(0.778, abs=1e-3)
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


def test_bundled_dataset_is_balanced_by_label_and_difficulty() -> None:
    dataset = load_dataset(DATASET)
    counts = {
        (label, difficulty): n
        for label, difficulty, n in dataset.group_by("label", "difficulty").len().iter_rows()
    }

    assert dataset.height == 180
    assert dataset["text"].n_unique() == 180
    assert counts == {
        (label, difficulty): 30
        for label in ("negative", "neutral", "positive")
        for difficulty in ("easy", "hard")
    }


def test_dataset_without_difficulty_column_gets_a_single_group(tmp_path: Path) -> None:
    path = tmp_path / "plain.csv"
    path.write_text("text,label\nSales rose sharply,positive\n", encoding="utf-8")

    assert load_dataset(path)["difficulty"].to_list() == ["all"]


def test_dataset_with_unknown_labels_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "bad.csv"
    path.write_text("text,label\nSales rose,bullish\n", encoding="utf-8")

    with pytest.raises(ValueError, match="unknown labels"):
        load_dataset(path)


def test_run_evaluation_writes_predictions_and_summary(tmp_path: Path) -> None:
    def always_neutral(texts: Sequence[str]) -> list[str]:
        return ["neutral"] * len(texts)

    def echo_truth(texts: Sequence[str]) -> list[str]:
        truth = dict(zip(dataset["text"], dataset["label"], strict=True))
        return [truth[text] for text in texts]

    dataset = load_dataset(DATASET)
    run = run_evaluation(
        DATASET, {"oracle": echo_truth, "baseline": always_neutral}, tmp_path, resamples=200
    )

    oracle, baseline = run.reports
    assert oracle.accuracy.value == oracle.accuracy.high == 1.0
    assert baseline.accuracy.value == pytest.approx(1 / 3, abs=1e-3)
    assert baseline.accuracy.low < 1 / 3 < baseline.accuracy.high
    assert run.comparisons[0].significant
    assert {"oracle_pred", "baseline_pred"} <= set(
        pl.read_csv(tmp_path / "eval_predictions.csv").columns
    )
    summary = pl.read_csv(tmp_path / "eval_summary.csv")
    assert summary["model"].to_list() == ["oracle", "baseline"]
    assert {"accuracy_ci_low", "macro_f1_ci_high"} <= set(summary.columns)
    by_difficulty = pl.read_csv(tmp_path / "eval_by_difficulty.csv")
    assert by_difficulty.filter(pl.col("model") == "baseline")["n"].to_list() == [90, 90]
    assert pl.read_csv(tmp_path / "eval_comparison.csv")["significant"].to_list() == [True]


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


class KeywordChain:
    def __init__(self) -> None:
        self.calls: list[dict] = []

    def invoke(self, inputs: dict) -> SentenceScores:
        self.calls.append(inputs)
        lines = inputs["sentences"].splitlines()
        return SentenceScores(scores=[0.8 if "up" in line else -0.8 for line in lines])


def test_batch_classifier_sends_several_sentences_per_request() -> None:
    chain = ScoresChain()
    classify = make_batch_classifier(chain, batch_size=15)

    labels = classify([f"sentence {i}" for i in range(45)])

    assert len(chain.calls) == 3
    sent = [
        line.split(". ", 1)[1] for call in chain.calls for line in call["sentences"].splitlines()
    ]
    assert sorted(sent) == sorted(f"sentence {i}" for i in range(45))
    assert labels == ["positive"] * 45


def test_batches_are_shuffled_but_labels_keep_input_order() -> None:
    texts = [f"up {i}" for i in range(15)] + [f"down {i}" for i in range(15)]
    chain = KeywordChain()

    labels = make_batch_classifier(chain, batch_size=15)(texts)

    assert labels == ["positive"] * 15 + ["negative"] * 15
    first_batch = chain.calls[0]["sentences"]
    assert "up" in first_batch and "down" in first_batch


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


def test_accuracy_uses_the_wilson_interval() -> None:
    estimate = accuracy_estimate(["positive"] * 10, ["positive"] * 8 + ["negative"] * 2)

    assert estimate == Estimate(0.8, 0.49, 0.943)
    assert accuracy_estimate(["neutral"] * 45, ["neutral"] * 45).high == 1.0


def test_bootstrap_interval_is_reproducible_and_brackets_the_estimate() -> None:
    truth = ["positive", "negative", "neutral"] * 20
    predicted = truth[:45] + ["neutral"] * 15

    first = bootstrap_interval(truth, predicted, macro_f1_score, resamples=300, seed=1)
    second = bootstrap_interval(truth, predicted, macro_f1_score, resamples=300, seed=1)

    assert first == second
    assert first[0] < macro_f1_score(truth, predicted) < first[1]
    assert bootstrap_interval(truth, truth, accuracy_score, resamples=50) == (1.0, 1.0)


def test_paired_difference_of_identical_models_is_zero() -> None:
    truth = ["positive", "negative", "neutral"] * 10
    predicted = ["positive"] * 30

    point, interval = paired_bootstrap_difference(
        truth, predicted, predicted, accuracy_score, resamples=100
    )

    assert point == 0.0
    assert interval == (0.0, 0.0)


def test_compare_models_flags_only_real_differences() -> None:
    truth = ["positive", "negative", "neutral"] * 30
    good = list(truth)
    also_good = truth[:-1] + ["positive"]
    bad = ["neutral"] * 90

    comparisons = {
        (c.model_a, c.model_b): c
        for c in compare_models(
            truth, {"good": good, "also_good": also_good, "bad": bad}, resamples=300
        )
    }

    assert comparisons[("good", "bad")].significant
    assert comparisons[("good", "bad")].macro_f1_diff.value > 0
    assert not comparisons[("good", "also_good")].significant


def test_estimate_formats_and_flattens_consistently() -> None:
    estimate = Estimate.of(0.12345, (-0.0101, 0.25))

    assert estimate == Estimate(0.123, -0.01, 0.25)
    assert not estimate.excludes_zero
    assert f"{estimate}" == "0.123  95% CI [-0.010, 0.250]"
    assert f"{estimate:+.3f}" == "+0.123  95% CI [-0.010, 0.250]"
    assert estimate.columns("f1") == {"f1": 0.123, "f1_ci_low": -0.01, "f1_ci_high": 0.25}
