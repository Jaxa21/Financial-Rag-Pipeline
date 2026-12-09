from __future__ import annotations

import pytest
from pydantic import ValidationError

from financial_rag.schema import DocumentAssessment, label_from_score
from tests.conftest import make_insight


@pytest.mark.parametrize(
    ("score", "label"),
    [
        (-1.0, "negative"),
        (-0.15, "negative"),
        (-0.1, "neutral"),
        (0.0, "neutral"),
        (0.14, "neutral"),
        (0.15, "positive"),
        (1.0, "positive"),
    ],
)
def test_label_is_derived_from_score(score: float, label: str) -> None:
    assert label_from_score(score) == label


def test_label_is_part_of_the_serialized_insight() -> None:
    dumped = make_insight("AAPL", 0.6).model_dump()

    assert dumped["sentiment_label"] == "positive"


@pytest.mark.parametrize("field", ["sentiment_score", "confidence"])
def test_out_of_range_values_are_rejected(field: str) -> None:
    values = {
        "company_name": "Apple Inc.",
        "sentiment_score": 0.2,
        "key_risk_factor": "supply chain",
        "evidence": "Supply is concentrated.",
        "confidence": 0.5,
    }
    values[field] = 1.5

    with pytest.raises(ValidationError):
        DocumentAssessment(**values)
