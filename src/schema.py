"""
Pydantic schema used to force the LLM to return strict, structured JSON
instead of free-form prose. This is passed to LangChain's
`.with_structured_output()`, which under the hood uses the model's
tool-calling / JSON-mode capabilities to guarantee a parseable result.
"""

from typing import Literal
from pydantic import BaseModel, Field


class FinancialInsight(BaseModel):
    """Structured sentiment & risk extraction result for a single financial document."""

    ticker: str = Field(
        description="Stock ticker symbol, e.g. AAPL, TSLA. Use 'UNKNOWN' if not identifiable from the text."
    )
    company_name: str = Field(
        description="Full company name if identifiable in the text, otherwise 'Unknown'."
    )
    sentiment_score: float = Field(
        ge=-1.0,
        le=1.0,
        description="Overall market sentiment expressed in the text, from -1 (very negative) to 1 (very positive).",
    )
    sentiment_label: Literal["negative", "neutral", "positive"] = Field(
        description="Categorical label consistent with sentiment_score."
    )
    key_risk_factor: str = Field(
        description="The single most significant business/market risk mentioned, phrased in a few words."
    )
    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Model's own confidence in this extraction, from 0 to 1.",
    )
