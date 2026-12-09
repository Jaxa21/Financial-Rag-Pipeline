from __future__ import annotations

import logging
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Annotated

import numpy as np
import polars as pl
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field
from scipy.stats import binomtest, bootstrap
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from financial_rag.config import Settings
from financial_rag.llm import build_structured_chain
from financial_rag.schema import SENTIMENT_LABELS, label_from_score

logger = logging.getLogger(__name__)

Classifier = Callable[[Sequence[str]], list[str]]
Metric = Callable[[Sequence[str], Sequence[str]], float]
Interval = tuple[float, float]

SENTENCE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a buy-side equity analyst. For each numbered sentence, rate how an investor "
            "in the company described would read it, from -1 (clearly negative) to 1 (clearly "
            "positive). Use values near 0 for neutral or purely factual statements. Judge every "
            "sentence on its own and return exactly one score per sentence, in the same order.",
        ),
        ("human", "{count} sentences:\n{sentences}"),
    ]
)
DEFAULT_BATCH_SIZE = 15
DEFAULT_SEED = 13
DEFAULT_RESAMPLES = 2000
CONFIDENCE_LEVEL = 0.95
LABELS = list(SENTIMENT_LABELS)
CI_LABEL = f"{CONFIDENCE_LEVEL:.0%} CI"


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float

    @classmethod
    def of(cls, value: float, interval: Interval) -> Estimate:
        low, high = interval
        return cls(round(float(value), 3), round(float(low), 3), round(float(high), 3))

    @property
    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0

    def columns(self, name: str) -> dict[str, float]:
        return {name: self.value, f"{name}_ci_low": self.low, f"{name}_ci_high": self.high}

    def __format__(self, spec: str) -> str:
        return f"{self.value:{spec or '.3f'}}  {CI_LABEL} [{self.low:.3f}, {self.high:.3f}]"


class SentenceScores(BaseModel):
    scores: list[Annotated[float, Field(ge=-1.0, le=1.0)]] = Field(
        description="One investor sentiment score per sentence, in input order, from -1 to 1."
    )


def make_batch_classifier(
    chain: Runnable, batch_size: int, attempts: int = 3, seed: int = DEFAULT_SEED
) -> Classifier:
    def score_batch(batch: Sequence[str]) -> list[float]:
        inputs = {
            "count": len(batch),
            "sentences": "\n".join(f"{index}. {text}" for index, text in enumerate(batch, 1)),
        }
        for _ in range(attempts):
            result = chain.invoke(inputs)
            if len(result.scores) == len(batch):
                return result.scores
            logger.warning("Expected %d scores, got %d, retrying", len(batch), len(result.scores))
        raise ValueError(f"Model did not return {len(batch)} scores after {attempts} attempts")

    def classify(texts: Sequence[str]) -> list[str]:
        order = list(range(len(texts)))
        random.Random(seed).shuffle(order)
        labels: list[str] = [""] * len(texts)
        for start in range(0, len(order), batch_size):
            positions = order[start : start + batch_size]
            scores = score_batch([texts[position] for position in positions])
            for position, score in zip(positions, scores, strict=True):
                labels[position] = label_from_score(score)
        return labels

    return classify


@dataclass(frozen=True)
class EvaluationReport:
    name: str
    n: int
    accuracy: Estimate
    macro_f1: Estimate
    per_class: pl.DataFrame
    confusion: pl.DataFrame
    by_group: pl.DataFrame


@dataclass(frozen=True)
class ModelComparison:
    model_a: str
    model_b: str
    accuracy_diff: Estimate
    macro_f1_diff: Estimate

    @property
    def significant(self) -> bool:
        return self.macro_f1_diff.excludes_zero


@dataclass(frozen=True)
class EvaluationRun:
    reports: list[EvaluationReport]
    comparisons: list[ModelComparison] = field(default_factory=list)


def load_dataset(path: Path) -> pl.DataFrame:
    df = pl.read_csv(path)
    missing = {"text", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
    group = (
        pl.col("difficulty").cast(pl.String).str.strip_chars().str.to_lowercase()
        if "difficulty" in df.columns
        else pl.lit("all")
    )
    df = df.select(
        "text", pl.col("label").str.strip_chars().str.to_lowercase(), group.alias("difficulty")
    )
    invalid = df.filter(~pl.col("label").is_in(SENTIMENT_LABELS))
    if invalid.height:
        raise ValueError(f"{path} has unknown labels: {invalid['label'].unique().to_list()}")
    return df


def build_llm_classifier(
    settings: Settings, batch_size: int = DEFAULT_BATCH_SIZE, seed: int = DEFAULT_SEED
) -> Classifier:
    chain = build_structured_chain(settings, SENTENCE_PROMPT, SentenceScores)
    return make_batch_classifier(chain, batch_size, seed=seed)


def build_finbert_classifier(model_name: str = "ProsusAI/finbert") -> Classifier:
    from transformers import pipeline

    classifier = pipeline("text-classification", model=model_name, truncation=True)

    def classify(texts: Sequence[str]) -> list[str]:
        return [
            prediction["label"].lower() for prediction in classifier(list(texts), batch_size=16)
        ]

    return classify


def _check_inputs(y_true: Sequence[str], y_pred: Sequence[str]) -> None:
    if len(y_true) != len(y_pred) or not len(y_true):
        raise ValueError("y_true and y_pred must be non-empty and of equal length")


def macro_f1_score(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    return f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0)


METRICS: dict[str, Metric] = {"accuracy": accuracy_score, "macro_f1": macro_f1_score}


def accuracy_estimate(y_true: Sequence[str], y_pred: Sequence[str]) -> Estimate:
    _check_inputs(y_true, y_pred)
    correct = int(accuracy_score(y_true, y_pred, normalize=False))
    interval = binomtest(correct, len(y_true)).proportion_ci(CONFIDENCE_LEVEL, method="wilson")
    return Estimate.of(correct / len(y_true), (interval.low, interval.high))


def _bootstrap(
    data: tuple[Sequence[str], ...],
    statistic: Callable[..., float],
    resamples: int,
    seed: int,
) -> Interval:
    result = bootstrap(
        data,
        statistic,
        paired=True,
        vectorized=False,
        n_resamples=resamples,
        confidence_level=CONFIDENCE_LEVEL,
        method="percentile",
        rng=np.random.default_rng(seed),
    )
    return float(result.confidence_interval.low), float(result.confidence_interval.high)


def bootstrap_interval(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    metric: Metric,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> Interval:
    _check_inputs(y_true, y_pred)
    return _bootstrap((y_true, y_pred), metric, resamples, seed)


def paired_bootstrap_difference(
    y_true: Sequence[str],
    pred_a: Sequence[str],
    pred_b: Sequence[str],
    metric: Metric,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> tuple[float, Interval]:
    _check_inputs(y_true, pred_a)
    _check_inputs(y_true, pred_b)

    def difference(truth: Sequence[str], a: Sequence[str], b: Sequence[str]) -> float:
        return metric(truth, a) - metric(truth, b)

    point = difference(y_true, pred_a, pred_b)
    return point, _bootstrap((y_true, pred_a, pred_b), difference, resamples, seed)


def evaluate_predictions(
    name: str,
    y_true: Sequence[str],
    y_pred: Sequence[str],
    groups: Sequence[str] | None = None,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> EvaluationReport:
    _check_inputs(y_true, y_pred)
    truth, predicted = np.asarray(y_true), np.asarray(y_pred)
    group_of = np.asarray(groups if groups is not None else ["all"] * len(truth))
    if len(group_of) != len(truth):
        raise ValueError("groups must have the same length as y_true")
    by_group = []
    for group in np.unique(group_of):
        members = group_of == group
        estimate = accuracy_estimate(truth[members], predicted[members])
        by_group.append(
            {"group": str(group), "n": int(members.sum()), **estimate.columns("accuracy")}
        )
    precision, recall, f1, support = precision_recall_fscore_support(
        truth, predicted, labels=LABELS, zero_division=0
    )
    matrix = confusion_matrix(truth, predicted, labels=LABELS)
    return EvaluationReport(
        name=name,
        n=len(truth),
        accuracy=accuracy_estimate(truth, predicted),
        macro_f1=Estimate.of(
            macro_f1_score(truth, predicted),
            bootstrap_interval(truth, predicted, macro_f1_score, resamples, seed),
        ),
        per_class=pl.DataFrame(
            {
                "label": LABELS,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": support,
            }
        ).with_columns(pl.col("precision", "recall", "f1").round(3)),
        confusion=pl.DataFrame(
            {"true": LABELS, **{label: matrix[:, i] for i, label in enumerate(LABELS)}}
        ),
        by_group=pl.DataFrame(by_group),
    )


def compare_models(
    y_true: Sequence[str],
    predictions: Mapping[str, Sequence[str]],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> list[ModelComparison]:
    comparisons = []
    for model_a, model_b in combinations(predictions, 2):
        differences = {
            name: Estimate.of(
                *paired_bootstrap_difference(
                    y_true, predictions[model_a], predictions[model_b], metric, resamples, seed
                )
            )
            for name, metric in METRICS.items()
        }
        comparisons.append(
            ModelComparison(model_a, model_b, differences["accuracy"], differences["macro_f1"])
        )
    return comparisons


def format_report(report: EvaluationReport) -> str:
    return "\n".join(
        [
            f"## {report.name} (n = {report.n})",
            "",
            f"accuracy: {report.accuracy}",
            f"macro F1: {report.macro_f1}",
            "",
            str(report.per_class),
            "",
            "confusion matrix (rows = true label, columns = predicted label)",
            str(report.confusion),
            "",
            "accuracy by difficulty",
            str(report.by_group),
        ]
    )


def format_comparison(comparison: ModelComparison) -> str:
    verdict = (
        f"significant ({CI_LABEL} excludes 0)"
        if comparison.significant
        else f"not significant ({CI_LABEL} includes 0)"
    )
    return "\n".join(
        [
            f"## {comparison.model_a} minus {comparison.model_b} (paired bootstrap)",
            "",
            f"accuracy difference: {comparison.accuracy_diff:+.3f}",
            f"macro F1 difference: {comparison.macro_f1_diff:+.3f}  {verdict}",
        ]
    )


def run_evaluation(
    dataset_path: Path,
    classifiers: Mapping[str, Classifier],
    output_dir: Path,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> EvaluationRun:
    dataset = load_dataset(dataset_path)
    texts = dataset["text"].to_list()
    labels = dataset["label"].to_list()
    groups = dataset["difficulty"].to_list()
    predictions: dict[str, list[str]] = {}
    reports = []
    for name, classify in classifiers.items():
        logger.info("Evaluating %s on %d sentences", name, len(texts))
        predictions[name] = classify(texts)
        reports.append(
            evaluate_predictions(name, labels, predictions[name], groups, resamples, seed)
        )
    comparisons = compare_models(labels, predictions, resamples, seed)

    output_dir.mkdir(parents=True, exist_ok=True)
    dataset.with_columns(
        pl.Series(f"{name}_pred", predicted) for name, predicted in predictions.items()
    ).write_csv(output_dir / "eval_predictions.csv")
    pl.DataFrame(
        [
            {
                "model": report.name,
                "n": report.n,
                **report.accuracy.columns("accuracy"),
                **report.macro_f1.columns("macro_f1"),
            }
            for report in reports
        ]
    ).write_csv(output_dir / "eval_summary.csv")
    pl.concat(
        [report.by_group.select(pl.lit(report.name).alias("model"), pl.all()) for report in reports]
    ).write_csv(output_dir / "eval_by_difficulty.csv")
    if comparisons:
        pl.DataFrame(
            [
                {
                    "model_a": comparison.model_a,
                    "model_b": comparison.model_b,
                    **comparison.accuracy_diff.columns("accuracy_diff"),
                    **comparison.macro_f1_diff.columns("macro_f1_diff"),
                    "significant": comparison.significant,
                }
                for comparison in comparisons
            ]
        ).write_csv(output_dir / "eval_comparison.csv")
    return EvaluationRun(reports, comparisons)
