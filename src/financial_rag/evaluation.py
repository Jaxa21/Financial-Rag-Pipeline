from __future__ import annotations

import logging
import math
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations
from pathlib import Path
from typing import Annotated

import polars as pl
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import Runnable
from pydantic import BaseModel, Field

from financial_rag.config import Settings
from financial_rag.llm import RETRYABLE_OUTPUT_ERRORS, build_chat_model
from financial_rag.schema import SENTIMENT_LABELS, label_from_score

logger = logging.getLogger(__name__)

Classifier = Callable[[Sequence[str]], list[str]]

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
Z_95 = 1.959963984540054
Metric = Callable[[Sequence[str], Sequence[str]], float]
Interval = tuple[float, float]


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
    accuracy: float
    accuracy_ci: Interval
    macro_f1: float
    macro_f1_ci: Interval
    per_class: pl.DataFrame
    confusion: pl.DataFrame
    by_group: pl.DataFrame


@dataclass(frozen=True)
class ModelComparison:
    model_a: str
    model_b: str
    accuracy_diff: float
    accuracy_diff_ci: Interval
    macro_f1_diff: float
    macro_f1_diff_ci: Interval

    @property
    def significant(self) -> bool:
        low, high = self.macro_f1_diff_ci
        return low > 0 or high < 0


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
    llm = build_chat_model(settings)
    chain = (SENTENCE_PROMPT | llm.with_structured_output(SentenceScores)).with_retry(
        retry_if_exception_type=RETRYABLE_OUTPUT_ERRORS, stop_after_attempt=3
    )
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
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and of equal length")


def per_class_scores(y_true: Sequence[str], y_pred: Sequence[str]) -> list[dict[str, float]]:
    _check_inputs(y_true, y_pred)
    pairs = Counter(zip(y_true, y_pred, strict=True))
    truth_counts = Counter(y_true)
    pred_counts = Counter(y_pred)
    rows = []
    for label in SENTIMENT_LABELS:
        true_positive = pairs[(label, label)]
        precision = true_positive / pred_counts[label] if pred_counts[label] else 0.0
        recall = true_positive / truth_counts[label] if truth_counts[label] else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {
                "label": label,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "support": truth_counts[label],
            }
        )
    return rows


def accuracy_score(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    _check_inputs(y_true, y_pred)
    return sum(truth == pred for truth, pred in zip(y_true, y_pred, strict=True)) / len(y_true)


def macro_f1_score(y_true: Sequence[str], y_pred: Sequence[str]) -> float:
    rows = per_class_scores(y_true, y_pred)
    return sum(row["f1"] for row in rows) / len(rows)


def wilson_interval(successes: int, total: int, z: float = Z_95) -> Interval:
    if total <= 0 or not 0 <= successes <= total:
        raise ValueError("successes must be between 0 and a positive total")
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    margin = (
        z
        * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total))
        / denominator
    )
    return max(0.0, centre - margin), min(1.0, centre + margin)


def _percentile(sorted_values: Sequence[float], quantile: float) -> float:
    position = quantile * (len(sorted_values) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    weight = position - lower
    return sorted_values[lower] * (1 - weight) + sorted_values[upper] * weight


def _resample_indices(n: int, resamples: int, seed: int) -> list[list[int]]:
    rng = random.Random(seed)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(resamples)]


def _interval(values: list[float], level: float) -> Interval:
    ordered = sorted(values)
    tail = (1 - level) / 2
    return _percentile(ordered, tail), _percentile(ordered, 1 - tail)


def bootstrap_interval(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    metric: Metric,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    level: float = CONFIDENCE_LEVEL,
) -> Interval:
    _check_inputs(y_true, y_pred)
    values = [
        metric([y_true[i] for i in sample], [y_pred[i] for i in sample])
        for sample in _resample_indices(len(y_true), resamples, seed)
    ]
    return _interval(values, level)


def paired_bootstrap_difference(
    y_true: Sequence[str],
    pred_a: Sequence[str],
    pred_b: Sequence[str],
    metric: Metric,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
    level: float = CONFIDENCE_LEVEL,
) -> tuple[float, Interval]:
    _check_inputs(y_true, pred_a)
    _check_inputs(y_true, pred_b)
    differences = []
    for sample in _resample_indices(len(y_true), resamples, seed):
        truth = [y_true[i] for i in sample]
        differences.append(
            metric(truth, [pred_a[i] for i in sample]) - metric(truth, [pred_b[i] for i in sample])
        )
    point = metric(y_true, pred_a) - metric(y_true, pred_b)
    return point, _interval(differences, level)


def _round_interval(interval: Interval) -> Interval:
    return round(interval[0], 3), round(interval[1], 3)


def evaluate_predictions(
    name: str,
    y_true: Sequence[str],
    y_pred: Sequence[str],
    groups: Sequence[str] | None = None,
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> EvaluationReport:
    _check_inputs(y_true, y_pred)
    groups = list(groups) if groups is not None else ["all"] * len(y_true)
    if len(groups) != len(y_true):
        raise ValueError("groups must have the same length as y_true")
    rows = per_class_scores(y_true, y_pred)
    per_class = pl.DataFrame(rows).with_columns(pl.col("precision", "recall", "f1").round(3))
    pairs = Counter(zip(y_true, y_pred, strict=True))
    confusion = pl.DataFrame(
        [
            {"true": truth, **{pred: pairs[(truth, pred)] for pred in SENTIMENT_LABELS}}
            for truth in SENTIMENT_LABELS
        ]
    )
    group_rows = []
    for group in sorted(set(groups)):
        members = [i for i, value in enumerate(groups) if value == group]
        correct = sum(y_true[i] == y_pred[i] for i in members)
        low, high = wilson_interval(correct, len(members))
        group_rows.append(
            {
                "group": group,
                "n": len(members),
                "accuracy": round(correct / len(members), 3),
                "ci_low": round(low, 3),
                "ci_high": round(high, 3),
            }
        )
    correct = sum(truth == pred for truth, pred in zip(y_true, y_pred, strict=True))
    return EvaluationReport(
        name=name,
        n=len(y_true),
        accuracy=round(correct / len(y_true), 3),
        accuracy_ci=_round_interval(wilson_interval(correct, len(y_true))),
        macro_f1=round(sum(row["f1"] for row in rows) / len(rows), 3),
        macro_f1_ci=_round_interval(
            bootstrap_interval(y_true, y_pred, macro_f1_score, resamples, seed)
        ),
        per_class=per_class,
        confusion=confusion,
        by_group=pl.DataFrame(group_rows),
    )


def compare_models(
    y_true: Sequence[str],
    predictions: Mapping[str, Sequence[str]],
    resamples: int = DEFAULT_RESAMPLES,
    seed: int = DEFAULT_SEED,
) -> list[ModelComparison]:
    comparisons = []
    for model_a, model_b in combinations(predictions, 2):
        pred_a, pred_b = predictions[model_a], predictions[model_b]
        accuracy_diff, accuracy_ci = paired_bootstrap_difference(
            y_true, pred_a, pred_b, accuracy_score, resamples, seed
        )
        f1_diff, f1_ci = paired_bootstrap_difference(
            y_true, pred_a, pred_b, macro_f1_score, resamples, seed
        )
        comparisons.append(
            ModelComparison(
                model_a=model_a,
                model_b=model_b,
                accuracy_diff=round(accuracy_diff, 3),
                accuracy_diff_ci=_round_interval(accuracy_ci),
                macro_f1_diff=round(f1_diff, 3),
                macro_f1_diff_ci=_round_interval(f1_ci),
            )
        )
    return comparisons


def _format_interval(interval: Interval) -> str:
    return f"[{interval[0]:.3f}, {interval[1]:.3f}]"


def format_report(report: EvaluationReport) -> str:
    lines = [
        f"## {report.name} (n = {report.n})",
        "",
        f"accuracy: {report.accuracy:.3f}  95% CI {_format_interval(report.accuracy_ci)}",
        f"macro F1: {report.macro_f1:.3f}  95% CI {_format_interval(report.macro_f1_ci)}",
        "",
        str(report.per_class),
        "",
        "confusion matrix (rows = true label, columns = predicted label)",
        str(report.confusion),
        "",
        "accuracy by difficulty",
        str(report.by_group),
    ]
    return "\n".join(lines)


def format_comparison(comparison: ModelComparison) -> str:
    verdict = (
        "significant at 95%"
        if comparison.significant
        else "not significant at 95% (interval includes 0)"
    )
    return "\n".join(
        [
            f"## {comparison.model_a} minus {comparison.model_b} (paired bootstrap)",
            "",
            f"accuracy difference: {comparison.accuracy_diff:+.3f}  95% CI "
            f"{_format_interval(comparison.accuracy_diff_ci)}",
            f"macro F1 difference: {comparison.macro_f1_diff:+.3f}  95% CI "
            f"{_format_interval(comparison.macro_f1_diff_ci)}  {verdict}",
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
                "accuracy": report.accuracy,
                "accuracy_ci_low": report.accuracy_ci[0],
                "accuracy_ci_high": report.accuracy_ci[1],
                "macro_f1": report.macro_f1,
                "macro_f1_ci_low": report.macro_f1_ci[0],
                "macro_f1_ci_high": report.macro_f1_ci[1],
            }
            for report in reports
        ]
    ).write_csv(output_dir / "eval_summary.csv")
    pl.concat(
        [report.by_group.with_columns(pl.lit(report.name).alias("model")) for report in reports]
    ).select("model", "group", "n", "accuracy", "ci_low", "ci_high").write_csv(
        output_dir / "eval_by_difficulty.csv"
    )
    if comparisons:
        pl.DataFrame(
            [
                {
                    "model_a": c.model_a,
                    "model_b": c.model_b,
                    "accuracy_diff": c.accuracy_diff,
                    "accuracy_diff_ci_low": c.accuracy_diff_ci[0],
                    "accuracy_diff_ci_high": c.accuracy_diff_ci[1],
                    "macro_f1_diff": c.macro_f1_diff,
                    "macro_f1_diff_ci_low": c.macro_f1_diff_ci[0],
                    "macro_f1_diff_ci_high": c.macro_f1_diff_ci[1],
                    "significant": c.significant,
                }
                for c in comparisons
            ]
        ).write_csv(output_dir / "eval_comparison.csv")
    return EvaluationRun(reports, comparisons)
