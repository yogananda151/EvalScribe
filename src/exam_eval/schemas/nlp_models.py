"""Data contracts produced by the NLP and LLM evaluation pipeline."""

from enum import Enum
from typing import Optional
from pydantic import BaseModel, Field, model_validator

from .common import BoundingBox


class CriterionSupportStatus(str, Enum):
    """Four-way semantic verification status for a single rubric criterion."""

    SUPPORTED = "supported"
    PARTIALLY_SUPPORTED = "partially_supported"
    NOT_ESTABLISHED = "not_established"
    CONTRADICTED = "contradicted"


class EvidenceMatch(BaseModel):
    """Candidate evidence sentence retrieved via SBERT and traced to its line bbox."""

    line_id: str = Field(..., min_length=1)
    page_number: int = Field(..., ge=1)
    bbox: BoundingBox
    sentence_text: str = Field(..., min_length=1)
    similarity_score: float = Field(..., ge=-1.0, le=1.0)


class NLIResult(BaseModel):
    """Cross-Encoder NLI probabilities comparing student text to a criterion."""

    entailment_prob: float = Field(..., ge=0.0, le=1.0)
    neutral_prob: float = Field(..., ge=0.0, le=1.0)
    contradiction_prob: float = Field(..., ge=0.0, le=1.0)
    predicted_status: CriterionSupportStatus

    @model_validator(mode="after")
    def validate_probability_simplex(self) -> "NLIResult":
        total = self.entailment_prob + self.neutral_prob + self.contradiction_prob
        if abs(total - 1.0) > 1e-3:
            raise ValueError(f"NLI probabilities must sum to 1.0 (got {total:.4f})")
        return self


class CriterionEvaluation(BaseModel):
    """Structured per-criterion assessment passed to the deterministic scoring engine."""

    criterion_id: str = Field(..., min_length=1)
    status: CriterionSupportStatus
    nli_result: Optional[NLIResult] = None
    evidence_matches: list[EvidenceMatch] = Field(default_factory=list)
    evidence_quote: str = Field(default="")
    missing_points: list[str] = Field(default_factory=list)
    explanation: str = Field(..., min_length=1)
    ocr_uncertainty_overlap: bool = Field(default=False)
    nli_llm_conflict: bool = Field(default=False)
