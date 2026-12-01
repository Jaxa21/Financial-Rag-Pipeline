from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, computed_field

SentimentLabel = Literal["negative", "neutral", "positive"]
SENTIMENT_LABELS: tuple[SentimentLabel, ...] = ("negative", "neutral", "positive")
NEUTRAL_BAND = 0.15


def label_from_score(score: float, neutral_band: float = NEUTRAL_BAND) -> SentimentLabel:
    if score >= neutral_band:
        return "positive"
    if score <= -neutral_band:
        return "negative"
    return "neutral"


class DocumentAssessment(BaseModel):
    company_name: str = Field(
        description="Full company name as written in the context, or 'Unknown' if it is not stated."
    )
    sentiment_score: float = Field(
        ge=-1.0,
        le=1.0,
        description=(
            "Overall sentiment of the context towards the company, from -1 (very negative) "
            "to 1 (very positive). Use values near 0 for mixed or purely factual text."
        ),
    )
    key_risk_factor: str = Field(
        description="The single most significant business or market risk, in at most ten words."
    )
    evidence: str = Field(
        description=(
            "One sentence copied word for word from the context that best supports "
            "the key risk factor."
        )
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "How well the context supports this assessment, from 0 (barely) to 1 (fully). "
            "Use low values when the context is short, off-topic or ambiguous."
        ),
    )


class FinancialInsight(BaseModel):
    ticker: str
    source: str
    doc_type: str
    published: date | None = None
    company_name: str
    sentiment_score: float = Field(ge=-1.0, le=1.0)
    key_risk_factor: str
    evidence: str
    evidence_grounded: bool
    confidence: float = Field(ge=0.0, le=1.0)
    n_chunks: int = Field(ge=1)
    model: str

    @computed_field
    @property
    def sentiment_label(self) -> SentimentLabel:
        return label_from_score(self.sentiment_score)
