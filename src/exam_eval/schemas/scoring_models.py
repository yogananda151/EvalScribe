"""Data contracts produced by the deterministic Python scoring engine."""

from pydantic import BaseModel, Field, model_validator

from .common import ReviewStatus
from .nlp_models import CriterionSupportStatus


class CriterionScore(BaseModel):
    """Marks awarded for one rubric criterion by deterministic Python logic."""

    criterion_id: str = Field(..., min_length=1)
    status: CriterionSupportStatus
    max_marks: float = Field(..., gt=0.0)
    awarded_marks: float = Field(..., ge=0.0)
    rule_applied: str = Field(..., min_length=1)

    @model_validator(mode="after")
    def validate_bounds(self) -> "CriterionScore":
        if self.awarded_marks > self.max_marks + 1e-6:
            raise ValueError(
                f"awarded_marks ({self.awarded_marks}) cannot exceed max_marks ({self.max_marks})"
            )
        return self


class QuestionScore(BaseModel):
    """Aggregated question score and verification routing metadata."""

    student_id: str = Field(..., min_length=1)
    sheet_id: str = Field(..., min_length=1)
    question_id: str = Field(..., min_length=1)
    criterion_scores: list[CriterionScore] = Field(default_factory=list)
    awarded_marks: float = Field(..., ge=0.0)
    max_marks: float = Field(..., gt=0.0)
    review_status: ReviewStatus = Field(default=ReviewStatus.PENDING)
    review_reasons: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_question_bounds(self) -> "QuestionScore":
        if self.awarded_marks > self.max_marks + 1e-6:
            raise ValueError(
                f"Question awarded_marks ({self.awarded_marks}) exceeds max_marks ({self.max_marks})"
            )
        return self


class EvaluationResult(BaseModel):
    """Complete evaluated answer-sheet result ready for dashboard & audit logging."""

    exam_id: str = Field(..., min_length=1)
    student_id: str = Field(..., min_length=1)
    sheet_id: str = Field(..., min_length=1)
    question_scores: list[QuestionScore] = Field(default_factory=list)
    total_awarded: float = Field(..., ge=0.0)
    total_max_marks: float = Field(..., gt=0.0)
    overall_review_status: ReviewStatus = Field(default=ReviewStatus.PENDING)
    audit_notes: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_total_bounds(self) -> "EvaluationResult":
        if self.total_awarded > self.total_max_marks + 1e-6:
            raise ValueError(
                f"total_awarded ({self.total_awarded}) exceeds total_max_marks ({self.total_max_marks})"
            )
        return self
