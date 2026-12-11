"""Public Pydantic data contracts shared across all exam_eval modules."""

from .common import BoundingBox, ReviewStatus
from .cv_models import (
    CharSpanMapping,
    PageImage,
    RecognizedAnswer,
    RecognizedLine,
    WordConfidence,
)
from .nlp_models import (
    CriterionEvaluation,
    CriterionSupportStatus,
    EvidenceMatch,
    NLIResult,
)
from .rubric_models import ExamRubric, QuestionRubric, RubricCriterion
from .scoring_models import CriterionScore, EvaluationResult, QuestionScore

__all__ = [
    "BoundingBox",
    "CharSpanMapping",
    "CriterionEvaluation",
    "CriterionScore",
    "CriterionSupportStatus",
    "EvaluationResult",
    "EvidenceMatch",
    "ExamRubric",
    "NLIResult",
    "PageImage",
    "QuestionRubric",
    "QuestionScore",
    "RecognizedAnswer",
    "RecognizedLine",
    "ReviewStatus",
    "RubricCriterion",
    "WordConfidence",
]
