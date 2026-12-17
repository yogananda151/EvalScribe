"""Unit tests for Phase 4 (P4.1) structured LLM evaluator, prompt builder, and retry logic."""

import json

import pytest

from exam_eval.nlp import (
    LLMConfig,
    LLMEvaluator,
    build_criterion_evaluation_prompt,
    check_ocr_uncertainty_overlap,
    clean_recognized_answer,
    detect_nli_llm_conflict,
    wrap_clean_text_as_recognized_answer,
)
from exam_eval.nlp.llm_evaluator import strip_json_fences
from exam_eval.schemas import (
    BoundingBox,
    CriterionSupportStatus,
    EvidenceMatch,
    NLIResult,
    QuestionRubric,
    RubricCriterion,
)
from exam_eval.scoring import score_question


def _sample_rubric() -> QuestionRubric:
    return QuestionRubric(
        question_id="Q21",
        question_text="Define Supervised Learning.",
        reference_answer="ML trained on labeled data with known inputs and outputs.",
        max_marks=2.0,
        criteria=[
            RubricCriterion(
                criterion_id="Q21_C1",
                description="Trained on labeled data",
                max_marks=1.0,
                keywords=["labeled", "data"],
            ),
            RubricCriterion(
                criterion_id="Q21_C2",
                description="Maps known inputs to predicted outputs",
                max_marks=1.0,
                keywords=["input", "output", "prediction"],
            ),
        ],
    )


def test_strip_json_fences_and_overlap_checks() -> None:
    fenced = '```json\n{"criteria_assessments": []}\n```'
    assert strip_json_fences(fenced) == '{"criteria_assessments": []}'

    # Numeric stripped prefix artifacts ("21", ".") should NOT trigger keyword overlap
    assert check_ocr_uncertainty_overlap(["21", "."], ["labeled", "data"], "labeled data") is False
    assert check_ocr_uncertainty_overlap(["patents"], ["patterns"], "identifies patents") is True
    assert check_ocr_uncertainty_overlap(["labeled"], ["data"], "uses labeled examples") is True


def test_nli_llm_conflict_detection() -> None:
    nli_contra = NLIResult(
        entailment_prob=0.05,
        neutral_prob=0.10,
        contradiction_prob=0.85,
        predicted_status=CriterionSupportStatus.CONTRADICTED,
    )
    assert detect_nli_llm_conflict(nli_contra, CriterionSupportStatus.SUPPORTED) is True
    assert detect_nli_llm_conflict(nli_contra, CriterionSupportStatus.CONTRADICTED) is False

    nli_high_ent = NLIResult(
        entailment_prob=0.88,
        neutral_prob=0.10,
        contradiction_prob=0.02,
        predicted_status=CriterionSupportStatus.SUPPORTED,
    )
    assert detect_nli_llm_conflict(nli_high_ent, CriterionSupportStatus.NOT_ESTABLISHED) is True


def test_llm_evaluator_retries_on_bad_json_then_scores() -> None:
    rubric = _sample_rubric()
    ans = wrap_clean_text_as_recognized_answer(
        "Q21",
        "stu_1",
        "Supervised learning uses labeled training data to predict outputs from inputs.",
    )
    ans = ans.model_copy(update={"uncertain_words": ["labeled"]})
    cleaned = clean_recognized_answer(ans)

    bbox = BoundingBox(x1=10, y1=10, x2=200, y2=40)
    ev = {
        "Q21_C1": [
            EvidenceMatch(
                line_id="l1", page_number=1, bbox=bbox, sentence_text=cleaned.clean_full_text, similarity_score=0.81
            )
        ],
        "Q21_C2": [],
    }
    nli_map = {
        "Q21_C1": NLIResult(
            entailment_prob=0.85, neutral_prob=0.12, contradiction_prob=0.03, predicted_status=CriterionSupportStatus.SUPPORTED
        ),
        "Q21_C2": NLIResult(
            entailment_prob=0.10, neutral_prob=0.10, contradiction_prob=0.80, predicted_status=CriterionSupportStatus.CONTRADICTED
        ),
    }

    prompt_str = build_criterion_evaluation_prompt(cleaned, rubric, ev, nli_map)
    assert "expected_output_schema" in prompt_str
    assert "Q21_C1" in prompt_str

    calls = {"count": 0}

    def flaky_transport(system_prompt: str, user_prompt: str) -> str:
        calls["count"] += 1
        if calls["count"] == 1:
            return "{not valid json"
        return json.dumps(
            {
                "criteria_assessments": [
                    {
                        "criterion_id": "Q21_C1",
                        "status": "supported",
                        "evidence_quote": "uses labeled training data",
                        "missing_points": [],
                        "explanation": "Student explicitly states labeled data.",
                    },
                    {
                        "criterion_id": "Q21_C2",
                        "status": "supported",
                        "evidence_quote": "predict outputs from inputs",
                        "missing_points": [],
                        "explanation": "Explains input-to-output prediction.",
                    },
                ]
            }
        )

    evaluator = LLMEvaluator(LLMConfig(strict_json_retries=2), transport_fn=flaky_transport)
    evals = evaluator.evaluate_question(cleaned, rubric, ev, nli_map)
    assert calls["count"] == 2
    assert evals[0].ocr_uncertainty_overlap is True  # 'labeled' in uncertain_words & keyword/quote
    assert evals[1].nli_llm_conflict is True  # NLI contradicted vs LLM supported

    q_score = score_question(rubric, evals, student_id="stu_1", sheet_id="clean_text")
    assert q_score.awarded_marks == pytest.approx(2.0)
    assert len(q_score.review_reasons) == 2


def test_llm_evaluator_skips_call_on_blank_answer() -> None:
    rubric = _sample_rubric()
    ans = wrap_clean_text_as_recognized_answer("Q21", "stu_blank", "   ")
    cleaned = clean_recognized_answer(ans)

    def should_not_be_called(sys_p: str, usr_p: str) -> str:
        raise AssertionError("Transport should not be called on empty student answers")

    evaluator = LLMEvaluator(LLMConfig(), transport_fn=should_not_be_called)
    evals = evaluator.evaluate_question(cleaned, rubric, {}, {})
    assert all(e.status == CriterionSupportStatus.NOT_ESTABLISHED for e in evals)
