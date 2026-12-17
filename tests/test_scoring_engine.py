"""Unit tests for Phase 4 (P4.2) deterministic Python rubric scoring engine."""

import pytest

from eval_grading import compute_grading_metrics
from exam_eval.schemas import (
    CriterionEvaluation,
    CriterionSupportStatus,
    ExamRubric,
    QuestionRubric,
    RecognizedAnswer,
    ReviewStatus,
    RubricCriterion,
)
from exam_eval.scoring import score_exam, score_question, score_single_criterion


def _make_ml_rubric() -> QuestionRubric:
    return QuestionRubric(
        question_id="Q1",
        question_text="Explain Machine Learning.",
        reference_answer="ML learns patterns from data to improve performance.",
        max_marks=3.0,
        criteria=[
            RubricCriterion(
                criterion_id="C1",
                description="Learning from data",
                max_marks=1.0,
                partial_credit_allowed=True,
                partial_credit_ratio=0.5,
            ),
            RubricCriterion(
                criterion_id="C2",
                description="Pattern identification",
                max_marks=1.0,
                partial_credit_allowed=False,
            ),
            RubricCriterion(
                criterion_id="C3",
                description="Performance improvement",
                max_marks=1.0,
                partial_credit_allowed=True,
                partial_credit_ratio=0.5,
            ),
        ],
    )


def test_single_criterion_scoring_rules() -> None:
    c_partial_ok = RubricCriterion(
        criterion_id="C1", description="Concept 1", max_marks=2.0, partial_credit_allowed=True, partial_credit_ratio=0.5
    )
    c_no_partial = RubricCriterion(
        criterion_id="C2", description="Concept 2", max_marks=2.0, partial_credit_allowed=False
    )

    s_full = score_single_criterion(
        c_partial_ok,
        CriterionEvaluation(criterion_id="C1", status=CriterionSupportStatus.SUPPORTED, explanation="ok"),
    )
    assert s_full.awarded_marks == pytest.approx(2.0)

    s_part = score_single_criterion(
        c_partial_ok,
        CriterionEvaluation(criterion_id="C1", status=CriterionSupportStatus.PARTIALLY_SUPPORTED, explanation="part"),
    )
    assert s_part.awarded_marks == pytest.approx(1.0)

    s_disallowed = score_single_criterion(
        c_no_partial,
        CriterionEvaluation(criterion_id="C2", status=CriterionSupportStatus.PARTIALLY_SUPPORTED, explanation="part"),
    )
    assert s_disallowed.awarded_marks == pytest.approx(0.0)

    s_contra = score_single_criterion(
        c_partial_ok,
        CriterionEvaluation(criterion_id="C1", status=CriterionSupportStatus.CONTRADICTED, explanation="wrong"),
    )
    assert s_contra.awarded_marks == pytest.approx(0.0)


def test_question_scoring_is_deterministic_and_flags_review() -> None:
    rubric = _make_ml_rubric()
    evals = [
        CriterionEvaluation(
            criterion_id="C1",
            status=CriterionSupportStatus.SUPPORTED,
            explanation="Clearly mentions data.",
        ),
        CriterionEvaluation(
            criterion_id="C2",
            status=CriterionSupportStatus.SUPPORTED,
            explanation="Mentions patterns.",
            ocr_uncertainty_overlap=True,
        ),
        CriterionEvaluation(
            criterion_id="C3",
            status=CriterionSupportStatus.PARTIALLY_SUPPORTED,
            explanation="Vague mention of accuracy.",
            nli_llm_conflict=True,
        ),
    ]

    run1 = score_question(rubric, evals, student_id="s1", sheet_id="sh1")
    run2 = score_question(rubric, evals, student_id="s1", sheet_id="sh1")
    assert run1 == run2
    assert run1.awarded_marks == pytest.approx(2.5)
    assert run1.review_status == ReviewStatus.NEEDS_REVIEW
    assert len(run1.review_reasons) == 2


def test_missing_unknown_and_duplicate_criterion_guards() -> None:
    rubric = _make_ml_rubric()

    # Unknown criterion ID from hallucinating LLM must raise
    with pytest.raises(ValueError, match="unknown criterion_id"):
        score_question(
            rubric,
            [CriterionEvaluation(criterion_id="C99", status=CriterionSupportStatus.SUPPORTED, explanation="x")],
            student_id="s1",
            sheet_id="sh1",
        )

    # Duplicate criterion ID must raise
    with pytest.raises(ValueError, match="Duplicate evaluation"):
        score_question(
            rubric,
            [
                CriterionEvaluation(criterion_id="C1", status=CriterionSupportStatus.SUPPORTED, explanation="a"),
                CriterionEvaluation(criterion_id="C1", status=CriterionSupportStatus.SUPPORTED, explanation="b"),
            ],
            student_id="s1",
            sheet_id="sh1",
        )

    # Missing criterion defaults safely to 0 and triggers NEEDS_REVIEW
    partial_submission = score_question(
        rubric,
        [CriterionEvaluation(criterion_id="C1", status=CriterionSupportStatus.SUPPORTED, explanation="a")],
        student_id="s1",
        sheet_id="sh1",
    )
    assert partial_submission.awarded_marks == pytest.approx(1.0)
    assert partial_submission.review_status == ReviewStatus.NEEDS_REVIEW
    assert "Missing evaluation for criterion C2" in partial_submission.review_reasons


def test_optional_criteria_cap_and_exam_optional_questions() -> None:
    q1 = QuestionRubric(
        question_id="Q1",
        question_text="Q1",
        reference_answer="Ref1",
        max_marks=2.0,
        allow_optional_criteria=True,
        criteria=[
            RubricCriterion(criterion_id="C1", description="A", max_marks=1.5),
            RubricCriterion(criterion_id="C2", description="B", max_marks=1.5),
        ],
    )
    q2 = QuestionRubric(
        question_id="Q2",
        question_text="Q2",
        reference_answer="Ref2",
        max_marks=2.0,
        criteria=[RubricCriterion(criterion_id="C1", description="A", max_marks=2.0)],
    )
    exam = ExamRubric(
        exam_id="ex1",
        title="Test Exam",
        questions=[q1, q2],
        total_marks=2.0,
        optional_question_count=1,
    )

    qs1 = score_question(
        q1,
        [
            CriterionEvaluation(criterion_id="C1", status=CriterionSupportStatus.SUPPORTED, explanation="ok"),
            CriterionEvaluation(criterion_id="C2", status=CriterionSupportStatus.SUPPORTED, explanation="ok"),
        ],
        student_id="s1",
        sheet_id="sh1",
    )
    # 1.5 + 1.5 capped cleanly at question max_marks = 2.0
    assert qs1.awarded_marks == pytest.approx(2.0)

    qs2 = score_question(
        q2,
        [CriterionEvaluation(criterion_id="C1", status=CriterionSupportStatus.PARTIALLY_SUPPORTED, explanation="half")],
        student_id="s1",
        sheet_id="sh1",
    )
    assert qs2.awarded_marks == pytest.approx(1.0)

    exam_res = score_exam(exam, [qs1, qs2], student_id="s1", sheet_id="sh1")
    # Best 1 of 2 questions -> Q1 (2.0), excluding Q2 (1.0)
    assert exam_res.total_awarded == pytest.approx(2.0)
    assert exam_res.overall_review_status == ReviewStatus.AUTO_APPROVED
    assert any("excluded: Q2" in note for note in exam_res.audit_notes)


def test_compute_grading_metrics() -> None:
    metrics = compute_grading_metrics([1.0, 2.0, 3.0, 4.0, 5.0], [1.0, 2.5, 3.0, 4.0, 4.5], max_score=5.0)
    assert metrics["mae"] == pytest.approx(0.2)
    assert metrics["qwk"] > 0.90
