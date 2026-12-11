"""Unit tests validating Pydantic data contracts across CV, NLP, and Scoring."""

import pytest
from pydantic import ValidationError

from exam_eval.schemas import (
    BoundingBox,
    CharSpanMapping,
    CriterionEvaluation,
    CriterionScore,
    CriterionSupportStatus,
    EvaluationResult,
    EvidenceMatch,
    ExamRubric,
    NLIResult,
    PageImage,
    QuestionRubric,
    QuestionScore,
    RecognizedAnswer,
    RecognizedLine,
    ReviewStatus,
    RubricCriterion,
    WordConfidence,
)


def test_end_to_end_contract_roundtrip() -> None:
    bbox = BoundingBox(x1=120, y1=300, x2=980, y2=355)
    assert bbox.width == 860
    assert bbox.height == 55

    page = PageImage(
        sheet_id="sheet_001",
        student_id="stu_01",
        page_number=1,
        image_path="data/interim/sheet_001_p1.png",
        width=1654,
        height=2339,
        dpi=250,
    )
    assert page.page_number == 1

    line = RecognizedLine(
        line_id="sheet_001_q1_l1",
        sheet_id="sheet_001",
        question_id="Q1",
        page_number=1,
        bbox=bbox,
        crop_path="data/interim/crops/sheet_001_q1_l1.png",
        text="Computers learn patterns from training data.",
        line_confidence=0.91,
        word_confidences=[
            WordConfidence(word="Computers", raw_prob=0.98, token_indices=[1, 2]),
            WordConfidence(
                word="patterns",
                raw_prob=0.62,
                calibrated_error_prob=0.35,
                is_uncertain=True,
                token_indices=[4],
            ),
        ],
    )

    recognized = RecognizedAnswer(
        student_id="stu_01",
        sheet_id="sheet_001",
        question_id="Q1",
        page_numbers=[1],
        lines=[line],
        full_text=line.text,
        char_spans=[
            CharSpanMapping(
                start_char=0,
                end_char=len(line.text),
                line_id=line.line_id,
                page_number=1,
                bbox=bbox,
            )
        ],
        uncertain_words=["patterns"],
        review_status=ReviewStatus.NEEDS_REVIEW,
    )

    rubric = ExamRubric(
        exam_id="ds_midterm_01",
        title="Data Science Unit Test",
        total_marks=2.0,
        questions=[
            QuestionRubric(
                question_id="Q1",
                question_text="Explain Machine Learning.",
                reference_answer="Machine learning enables systems to learn patterns from data.",
                max_marks=2.0,
                criteria=[
                    RubricCriterion(
                        criterion_id="C1",
                        description="Learning from data",
                        max_marks=1.0,
                        keywords=["data", "examples"],
                    ),
                    RubricCriterion(
                        criterion_id="C2",
                        description="Pattern identification",
                        max_marks=1.0,
                        keywords=["patterns"],
                    ),
                ],
            )
        ],
    )

    evaluation = CriterionEvaluation(
        criterion_id="C2",
        status=CriterionSupportStatus.SUPPORTED,
        nli_result=NLIResult(
            entailment_prob=0.88,
            neutral_prob=0.10,
            contradiction_prob=0.02,
            predicted_status=CriterionSupportStatus.SUPPORTED,
        ),
        evidence_matches=[
            EvidenceMatch(
                line_id=line.line_id,
                page_number=1,
                bbox=bbox,
                sentence_text=line.text,
                similarity_score=0.82,
            )
        ],
        evidence_quote="learn patterns from training data",
        explanation="Student explicitly states pattern learning from data.",
        ocr_uncertainty_overlap=True,
    )

    result = EvaluationResult(
        exam_id=rubric.exam_id,
        student_id=recognized.student_id,
        sheet_id=recognized.sheet_id,
        total_awarded=2.0,
        total_max_marks=2.0,
        overall_review_status=ReviewStatus.NEEDS_REVIEW,
        question_scores=[
            QuestionScore(
                student_id="stu_01",
                sheet_id="sheet_001",
                question_id="Q1",
                awarded_marks=2.0,
                max_marks=2.0,
                review_status=ReviewStatus.NEEDS_REVIEW,
                review_reasons=["Uncertain OCR word 'patterns' overlaps criterion C2"],
                criterion_scores=[
                    CriterionScore(
                        criterion_id="C1",
                        status=CriterionSupportStatus.SUPPORTED,
                        max_marks=1.0,
                        awarded_marks=1.0,
                        rule_applied="supported -> 100% marks",
                    ),
                    CriterionScore(
                        criterion_id="C2",
                        status=evaluation.status,
                        max_marks=1.0,
                        awarded_marks=1.0,
                        rule_applied="supported -> 100% marks",
                    ),
                ],
            )
        ],
    )

    payload = result.model_dump_json()
    restored = EvaluationResult.model_validate_json(payload)
    assert restored == result


def test_invalid_bounding_box_raises() -> None:
    with pytest.raises(ValidationError):
        BoundingBox(x1=100, y1=200, x2=100, y2=260)
    with pytest.raises(ValidationError):
        BoundingBox(x1=100, y1=250, x2=200, y2=240)


def test_invalid_char_span_raises() -> None:
    bbox = BoundingBox(x1=0, y1=0, x2=50, y2=20)
    with pytest.raises(ValidationError):
        CharSpanMapping(start_char=10, end_char=5, line_id="l1", page_number=1, bbox=bbox)


def test_rubric_sum_and_duplicate_id_validation() -> None:
    c1 = RubricCriterion(criterion_id="C1", description="Concept A", max_marks=2.0)
    c2 = RubricCriterion(criterion_id="C2", description="Concept B", max_marks=2.0)

    with pytest.raises(ValidationError, match="must equal question max_marks"):
        QuestionRubric(
            question_id="Q1",
            question_text="Question",
            reference_answer="Answer",
            max_marks=5.0,
            criteria=[c1, c2],
        )

    with pytest.raises(ValidationError, match="Duplicate criterion_id"):
        QuestionRubric(
            question_id="Q1",
            question_text="Question",
            reference_answer="Answer",
            max_marks=4.0,
            criteria=[c1, c1],
        )

    q_optional = QuestionRubric(
        question_id="Q1",
        question_text="Question",
        reference_answer="Answer",
        max_marks=3.0,
        criteria=[c1, c2],
        allow_optional_criteria=True,
    )
    assert q_optional.max_marks == 3.0


def test_nli_probability_simplex_validation() -> None:
    with pytest.raises(ValidationError, match="must sum to 1.0"):
        NLIResult(
            entailment_prob=0.8,
            neutral_prob=0.4,
            contradiction_prob=0.1,
            predicted_status=CriterionSupportStatus.SUPPORTED,
        )


def test_scoring_bounds_validation() -> None:
    with pytest.raises(ValidationError, match="cannot exceed max_marks"):
        CriterionScore(
            criterion_id="C1",
            status=CriterionSupportStatus.SUPPORTED,
            max_marks=1.0,
            awarded_marks=1.5,
            rule_applied="invalid",
        )

    with pytest.raises(ValidationError, match="exceeds total_max_marks"):
        EvaluationResult(
            exam_id="ex1",
            student_id="s1",
            sheet_id="sh1",
            question_scores=[],
            total_awarded=12.0,
            total_max_marks=10.0,
        )
