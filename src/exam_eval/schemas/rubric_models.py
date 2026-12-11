"""Data contracts for faculty-defined questions, reference answers, and rubrics."""

from typing import Optional
from pydantic import BaseModel, Field, model_validator


class RubricCriterion(BaseModel):
    """Single atomic concept criterion inside a question's marking scheme."""

    criterion_id: str = Field(..., min_length=1)
    description: str = Field(..., min_length=1)
    max_marks: float = Field(..., gt=0.0)
    keywords: list[str] = Field(default_factory=list)
    partial_credit_allowed: bool = Field(default=True)
    partial_credit_ratio: float = Field(default=0.5, ge=0.0, le=1.0)


class QuestionRubric(BaseModel):
    """Question specification with reference answer and concept criteria."""

    question_id: str = Field(..., min_length=1)
    question_text: str = Field(..., min_length=1)
    reference_answer: str = Field(..., min_length=1)
    max_marks: float = Field(..., gt=0.0)
    criteria: list[RubricCriterion] = Field(..., min_length=1)
    allow_optional_criteria: bool = Field(default=False)

    @model_validator(mode="after")
    def validate_criteria_totals(self) -> "QuestionRubric":
        criteria_ids = [c.criterion_id for c in self.criteria]
        if len(criteria_ids) != len(set(criteria_ids)):
            raise ValueError("Duplicate criterion_id detected in QuestionRubric")

        criteria_sum = sum(c.max_marks for c in self.criteria)
        if self.allow_optional_criteria:
            if criteria_sum + 1e-6 < self.max_marks:
                raise ValueError(
                    f"Criteria sum ({criteria_sum}) cannot be less than question max_marks ({self.max_marks})"
                )
        elif abs(criteria_sum - self.max_marks) > 1e-6:
            raise ValueError(
                f"Criteria max_marks sum ({criteria_sum}) must equal question max_marks ({self.max_marks})"
            )
        return self


class ExamRubric(BaseModel):
    """Full examination rubric configuration uploaded by faculty."""

    exam_id: str = Field(..., min_length=1)
    title: str = Field(..., min_length=1)
    questions: list[QuestionRubric] = Field(..., min_length=1)
    total_marks: float = Field(..., gt=0.0)
    optional_question_count: Optional[int] = Field(default=None, ge=1)

    @model_validator(mode="after")
    def validate_exam_totals(self) -> "ExamRubric":
        question_ids = [q.question_id for q in self.questions]
        if len(question_ids) != len(set(question_ids)):
            raise ValueError("Duplicate question_id detected in ExamRubric")

        if self.optional_question_count is None:
            q_sum = sum(q.max_marks for q in self.questions)
            if abs(q_sum - self.total_marks) > 1e-6:
                raise ValueError(
                    f"Question max_marks sum ({q_sum}) must equal exam total_marks ({self.total_marks})"
                )
        return self
