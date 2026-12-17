"""Deterministic scoring and cross-stage verification modules."""

from .rubric_engine import score_exam, score_question, score_single_criterion
from .verification_gate import (
    VerificationGateConfig,
    VerificationGateDecision,
    evaluate_verification_gate,
    score_question_with_gate,
)

__all__ = [
    "VerificationGateConfig",
    "VerificationGateDecision",
    "evaluate_verification_gate",
    "score_exam",
    "score_question",
    "score_question_with_gate",
    "score_single_criterion",
]
