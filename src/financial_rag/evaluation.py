from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import polars as pl
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from financial_rag.config import Settings
from financial_rag.schema import SENTIMENT_LABELS, label_from_score

logger = logging.getLogger(__name__)

Classifier = Callable[[Sequence[str]], list[str]]

SENTENCE_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a buy-side equity analyst. Rate how an investor in the company described "
            "would read the sentence, from -1 (clearly negative) to 1 (clearly positive). "
            "Use values near 0 for neutral or purely factual statements.",
        ),
        ("human", "{text}"),
    ]
)


class SentenceSentiment(BaseModel):
    sentiment_score: float = Field(
        ge=-1.0, le=1.0, description="Investor sentiment of the sentence, from -1 to 1."
    )


@dataclass(frozen=True)
class EvaluationReport:
    name: str
    accuracy: float
    macro_f1: float
    per_class: pl.DataFrame
    confusion: pl.DataFrame


def load_dataset(path: Path) -> pl.DataFrame:
    df = pl.read_csv(path)
    missing = {"text", "label"} - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
    df = df.select("text", pl.col("label").str.strip_chars().str.to_lowercase())
    invalid = df.filter(~pl.col("label").is_in(SENTIMENT_LABELS))
    if invalid.height:
        raise ValueError(f"{path} has unknown labels: {invalid['label'].unique().to_list()}")
    return df


def build_llm_classifier(settings: Settings) -> Classifier:
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY is not set. Copy .env.example to .env and add your key.")
    from langchain_openai import ChatOpenAI

    llm = ChatOpenAI(
        model=settings.llm_model,
        temperature=settings.llm_temperature,
        api_key=settings.openai_api_key,
        timeout=settings.llm_timeout,
        max_retries=2,
    )
    chain = (SENTENCE_PROMPT | llm.with_structured_output(SentenceSentiment)).with_retry(
        stop_after_attempt=3
    )

    def classify(texts: Sequence[str]) -> list[str]:
        results = chain.batch([{"text": text} for text in texts], config={"max_concurrency": 8})
        return [label_from_score(result.sentiment_score) for result in results]

    return classify


def build_finbert_classifier(model_name: str = "ProsusAI/finbert") -> Classifier:
    from transformers import pipeline

    classifier = pipeline("text-classification", model=model_name, truncation=True)

    def classify(texts: Sequence[str]) -> list[str]:
        return [
            prediction["label"].lower() for prediction in classifier(list(texts), batch_size=16)
        ]

    return classify


def evaluate_predictions(
    name: str, y_true: Sequence[str], y_pred: Sequence[str]
) -> EvaluationReport:
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and of equal length")
    pairs = list(zip(y_true, y_pred, strict=True))
    rows = []
    for label in SENTIMENT_LABELS:
        true_positive = sum(1 for truth, pred in pairs if truth == label and pred == label)
        predicted = sum(1 for _, pred in pairs if pred == label)
        support = sum(1 for truth, _ in pairs if truth == label)
        precision = true_positive / predicted if predicted else 0.0
        recall = true_positive / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        rows.append(
            {"label": label, "precision": precision, "recall": recall, "f1": f1, "support": support}
        )
    per_class = pl.DataFrame(rows).with_columns(pl.col("precision", "recall", "f1").round(3))
    confusion = pl.DataFrame(
        [
            {
                "true": truth,
                **{
                    pred: sum(1 for t, p in pairs if t == truth and p == pred)
                    for pred in SENTIMENT_LABELS
                },
            }
            for truth in SENTIMENT_LABELS
        ]
    )
    accuracy = sum(1 for truth, pred in pairs if truth == pred) / len(pairs)
    macro_f1 = sum(row["f1"] for row in rows) / len(rows)
    return EvaluationReport(name, round(accuracy, 3), round(macro_f1, 3), per_class, confusion)


def format_report(report: EvaluationReport) -> str:
    lines = [
        f"## {report.name}",
        "",
        f"accuracy: {report.accuracy:.3f}  macro F1: {report.macro_f1:.3f}",
        "",
        str(report.per_class),
        "",
        "confusion matrix (rows = true label, columns = predicted label)",
        str(report.confusion),
    ]
    return "\n".join(lines)


def run_evaluation(
    dataset_path: Path, classifiers: Mapping[str, Classifier], output_dir: Path
) -> list[EvaluationReport]:
    dataset = load_dataset(dataset_path)
    texts = dataset["text"].to_list()
    labels = dataset["label"].to_list()
    predictions = dataset
    reports = []
    for name, classify in classifiers.items():
        logger.info("Evaluating %s on %d sentences", name, len(texts))
        predicted = classify(texts)
        predictions = predictions.with_columns(pl.Series(f"{name}_pred", predicted))
        reports.append(evaluate_predictions(name, labels, predicted))
    output_dir.mkdir(parents=True, exist_ok=True)
    predictions.write_csv(output_dir / "eval_predictions.csv")
    summary = pl.DataFrame(
        [{"model": r.name, "accuracy": r.accuracy, "macro_f1": r.macro_f1} for r in reports]
    )
    summary.write_csv(output_dir / "eval_summary.csv")
    return reports
