"""Phase 4 (P4.2): Deterministic Python rubric scoring engine.

Strictly separates qualitative assessment (NLP/LLM) from arithmetic mark allocation.
Identical validated CriterionEvaluation inputs always yield identical QuestionScore and
EvaluationResult outputs.
"""

from __future__ import annotations

from typing import Sequence

from exam_eval.schemas import (
    CriterionEvaluation,
    CriterionScore,
    CriterionSupportStatus,
    EvaluationResult,
    ExamRubric,
    QuestionRubric,
    QuestionScore,
    RecognizedAnswer,
    ReviewStatus,
    RubricCriterion,
)


def _round_marks(value: float, increment: float | None = None) -> float:
    """Optionally snap score to a fixed marking step (e.g. 0.5) cleanly."""
    if increment is not None and increment > 0:
        snapped = round(value / increment) * increment
        return round(snapped, 4)
    return round(value, 4)


def score_single_criterion(
    criterion: RubricCriterion,
    evaluation: CriterionEvaluation,
    rounding_increment: float | None = None,
) -> CriterionScore:
    """Deterministically compute marks for a single criterion from its support status."""
    status = evaluation.status
    if status == CriterionSupportStatus.SUPPORTED:
        raw_award = criterion.max_marks
        rule = "supported -> 100% max_marks"
    elif status == CriterionSupportStatus.PARTIALLY_SUPPORTED:
        if criterion.partial_credit_allowed:
            raw_award = criterion.max_marks * criterion.partial_credit_ratio
            rule = f"partially_supported -> {criterion.partial_credit_ratio:.0%} partial credit"
        else:
            raw_award = 0.0
            rule = "partially_supported -> partial credit disabled (0.0)"
    elif status == CriterionSupportStatus.CONTRADICTED:
        raw_award = 0.0
        rule = "contradicted -> 0.0"
    else:
        raw_award = 0.0
        rule = "not_established -> 0.0"

    awarded = min(criterion.max_marks, max(0.0, _round_marks(raw_award, rounding_increment)))
    return CriterionScore(
        criterion_id=criterion.criterion_id,
        status=status,
        max_marks=criterion.max_marks,
        awarded_marks=awarded,
        rule_applied=rule,
    )


def score_question(
    rubric: QuestionRubric,
    evaluations: Sequence[CriterionEvaluation],
    student_id: str,
    sheet_id: str,
    recognized_answer: RecognizedAnswer | None = None,
    rounding_increment: float | None = None,
) -> QuestionScore:
    """Deterministically score a single question from validated criterion assessments."""
    rubric_ids = {c.criterion_id for c in rubric.criteria}
    eval_by_id: dict[str, CriterionEvaluation] = {}
    for ev in evaluations:
        if ev.criterion_id not in rubric_ids:
            raise ValueError(
                f"Evaluation references unknown criterion_id '{ev.criterion_id}' for {rubric.question_id}"
            )
        if ev.criterion_id in eval_by_id:
            raise ValueError(
                f"Duplicate evaluation for criterion_id '{ev.criterion_id}' in {rubric.question_id}"
            )
        eval_by_id[ev.criterion_id] = ev

    criterion_scores: list[CriterionScore] = []
    review_reasons: list[str] = []

    for crit in rubric.criteria:
        ev = eval_by_id.get(crit.criterion_id)
        if ev is None:
            # Fail safe: missing criterion assessment receives 0 and triggers human review
            ev = CriterionEvaluation(
                criterion_id=crit.criterion_id,
                status=CriterionSupportStatus.NOT_ESTABLISHED,
                explanation="Missing criterion evaluation; defaulted to not_established.",
            )
            review_reasons.append(f"Missing evaluation for criterion {crit.criterion_id}")

        if ev.ocr_uncertainty_overlap:
            review_reasons.append(f"Uncertain OCR text overlaps criterion {crit.criterion_id}")
        if ev.nli_llm_conflict:
            review_reasons.append(f"NLI and LLM disagree on criterion {crit.criterion_id}")

        criterion_scores.append(
            score_single_criterion(crit, ev, rounding_increment=rounding_increment)
        )

    raw_total = sum(cs.awarded_marks for cs in criterion_scores)
    capped_total = min(rubric.max_marks, max(0.0, _round_marks(raw_total, rounding_increment)))

    if recognized_answer is not None and recognized_answer.review_status == ReviewStatus.NEEDS_REVIEW:
        if recognized_answer.uncertain_words and not any("OCR" in r for r in review_reasons):
            review_reasons.append(
                f"Uncertain OCR words present: {', '.join(recognized_answer.uncertain_words[:5])}"
            )

    review_status = (
        ReviewStatus.NEEDS_REVIEW if review_reasons else ReviewStatus.AUTO_APPROVED
    )
    return QuestionScore(
        student_id=student_id,
        sheet_id=sheet_id,
        question_id=rubric.question_id,
        criterion_scores=criterion_scores,
        awarded_marks=capped_total,
        max_marks=rubric.max_marks,
        review_status=review_status,
        review_reasons=review_reasons,
    )


def score_exam(
    exam_rubric: ExamRubric,
    question_scores: Sequence[QuestionScore],
    student_id: str,
    sheet_id: str,
    rounding_increment: float | None = None,
) -> EvaluationResult:
    """Aggregate QuestionScores into a deterministic exam-level EvaluationResult."""
    valid_qids = {q.question_id for q in exam_rubric.questions}
    seen_qids: set[str] = set()
    ordered_scores: list[QuestionScore] = []

    for qs in question_scores:
        if qs.question_id not in valid_qids:
            raise ValueError(f"Unknown question_id '{qs.question_id}' for exam '{exam_rubric.exam_id}'")
        if qs.question_id in seen_qids:
            raise ValueError(f"Duplicate QuestionScore for '{qs.question_id}'")
        seen_qids.add(qs.question_id)
        ordered_scores.append(qs)

    audit_notes: list[str] = []

    if exam_rubric.optional_question_count is not None:
        limit = exam_rubric.optional_question_count
        ranked = sorted(ordered_scores, key=lambda q: (-q.awarded_marks, q.question_id))
        counted = ranked[:limit]
        dropped = ranked[limit:]
        raw_sum = sum(q.awarded_marks for q in counted)
        if dropped:
            dropped_ids = ", ".join(q.question_id for q in dropped)
            audit_notes.append(
                f"Optional-question rule (best {limit}) excluded: {dropped_ids}"
            )
    else:
        raw_sum = sum(q.awarded_marks for q in ordered_scores)

    total_awarded = min(
        exam_rubric.total_marks, max(0.0, _round_marks(raw_sum, rounding_increment))
    )
    any_needs_review = any(q.review_status == ReviewStatus.NEEDS_REVIEW for q in ordered_scores)
    overall_status = (
        ReviewStatus.NEEDS_REVIEW if any_needs_review else ReviewStatus.AUTO_APPROVED
    )

    return EvaluationResult(
        exam_id=exam_rubric.exam_id,
        student_id=student_id,
        sheet_id=sheet_id,
        question_scores=ordered_scores,
        total_awarded=total_awarded,
        total_max_marks=exam_rubric.total_marks,
        overall_review_status=overall_status,
        audit_notes=audit_notes,
    )
