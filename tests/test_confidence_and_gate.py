"""Unit tests for Phase 5 OCR confidence calibration, re-recognition, and gate."""

from pathlib import Path

import numpy as np
import pytest
import torch

from calibrate_confidence import label_predicted_words_against_gt
from exam_eval.cv import (
    ConfidenceCalibrator,
    TrOCRConfig,
    TrOCRRecognizer,
    compute_calibration_metrics,
    compute_line_ink_stats,
    extract_word_uncertainty_features,
    rerecognize_answer_lines,
    rerecognize_line_with_fallback,
)
from exam_eval.cv.confidence import compute_step_logit_stats
from exam_eval.schemas import (
    BoundingBox,
    CharSpanMapping,
    CriterionEvaluation,
    CriterionSupportStatus,
    EvidenceMatch,
    NLIResult,
    QuestionRubric,
    RecognizedAnswer,
    RecognizedLine,
    ReviewStatus,
    RubricCriterion,
    WordConfidence,
)
from exam_eval.scoring import VerificationGateConfig, score_question_with_gate


class _MultiVariantStubTokenizer:
    all_special_ids = [0, 2]

    def __init__(self, responses: list[tuple[list[int], list[float], str]]) -> None:
        self._responses = responses
        self._idx = 0
        self._tok_map = {
            10: "ĠMachine",
            11: "Ġpat",
            12: "ents",
            13: "Ġpatterns",
            14: "Ġlearning",
        }

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self._tok_map.get(i, "<unk>") for i in ids]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        _, _, txt = self._responses[self._idx % len(self._responses)]
        self._idx += 1
        return txt


class _MultiVariantStubProcessor:
    def __init__(self, responses: list[tuple[list[int], list[float], str]]) -> None:
        self.tokenizer = _MultiVariantStubTokenizer(responses)

    def __call__(self, images, return_tensors: str = "pt"):
        from types import SimpleNamespace

        return SimpleNamespace(pixel_values=torch.zeros((len(images), 3, 384, 384), dtype=torch.float32))


class _MultiVariantStubModel:
    def __init__(self, responses: list[tuple[list[int], list[float], str]]) -> None:
        self._responses = responses
        self._call = 0

    def generate(self, pixel_values, **kwargs):
        from types import SimpleNamespace

        n = pixel_values.shape[0]
        rows = []
        probs_rows = []
        for i in range(n):
            ids, probs, _ = self._responses[(self._call + i) % len(self._responses)]
            rows.append([0] + ids + [2])
            probs_rows.append(probs)
        self._last_probs = probs_rows
        self._call += n
        seq = torch.tensor(rows, dtype=torch.long)
        beam_idx = torch.zeros_like(seq[:, 1:]) if kwargs.get("num_beams", 1) > 1 else None
        return SimpleNamespace(sequences=seq, scores=(), beam_indices=beam_idx)

    def compute_transition_scores(self, sequences, scores, beam_indices=None, normalize_logits=True):
        return torch.tensor([[np.log(p) for p in r] for r in self._last_probs], dtype=torch.float32)


def test_word_features_step_logits_and_ink_omission() -> None:
    logits_step0 = torch.tensor([[8.0, 1.0, 0.5]])
    logits_step1 = torch.tensor([[1.1, 1.0, 0.9]])
    ent0, marg0 = compute_step_logit_stats([logits_step0, logits_step1], None, 0, 0, 0.9)
    ent1, marg1 = compute_step_logit_stats([logits_step0, logits_step1], None, 0, 1, 0.4)
    assert ent0 < ent1
    assert marg0 > marg1

    feats = extract_word_uncertainty_features(
        tokens=["Ġlearn", "ing", "Ġpat", "ents"],
        token_probs=[0.95, 0.92, 0.80, 0.45],
        token_entropies=[0.1, 0.15, 0.5, 1.4],
        token_margins=[0.90, 0.85, 0.55, 0.12],
    )
    assert [f.word for f in feats] == ["learning", "patents"]
    assert feats[1].min_prob == pytest.approx(0.45)
    assert feats[1].max_entropy == pytest.approx(1.4)
    assert feats[1].min_margin == pytest.approx(0.12)

    # Synthetic white strip with dark horizontal ink spanning 200px but only 1 char decoded
    strip = np.full((50, 300), 255, dtype=np.uint8)
    strip[20:32, 30:230] = 20
    ink_short = compute_line_ink_stats(strip, "a")
    assert ink_short.omission_suspected is True

    ink_normal = compute_line_ink_stats(strip, "Machine learning")
    assert ink_normal.omission_suspected is False


def test_confidence_calibrator_fit_save_load_and_word_alignment(tmp_path: Path) -> None:
    feats = extract_word_uncertainty_features(
        tokens=["Ġalpha", "Ġbeta", "Ġgama", "Ġdelta", "Ġeps", "Ġzeta"],
        token_probs=[0.98, 0.96, 0.52, 0.94, 0.48, 0.95],
    )
    paired = label_predicted_words_against_gt(feats, "alpha beta gamma delta epsilon zeta")
    labels = [lbl for _, lbl in paired]
    assert labels == [0, 0, 1, 0, 1, 0]

    X = [f.to_feature_vector() for f, _ in paired] * 3
    y = labels * 3
    cal = ConfidenceCalibrator.fit(X, y, error_threshold=0.35)
    cal_path = cal.save(tmp_path / "cal.json")
    loaded = ConfidenceCalibrator.load(cal_path)

    p_err_low_conf = loaded.predict_error_prob(feats[2])
    p_err_high_conf = loaded.predict_error_prob(feats[0])
    assert p_err_low_conf > p_err_high_conf

    metrics = compute_calibration_metrics(y, [loaded.predict_error_prob(f) for f, _ in paired] * 3)
    assert metrics["auroc"] > 0.90
    assert 0.0 <= metrics["ece"] <= 1.0


def test_rerecognize_line_resolves_uncertain_word(tmp_path: Path) -> None:
    crop_path = tmp_path / "line1.png"
    img = np.full((48, 280), 255, dtype=np.uint8)
    img[18:30, 20:220] = 30
    from PIL import Image

    Image.fromarray(img).save(crop_path)

    responses = [
        ([10, 13, 2], [0.96, 0.95, 0.99], "Machine patterns"),
        ([10, 13, 2], [0.95, 0.94, 0.99], "Machine patterns"),
    ]
    proc = _MultiVariantStubProcessor(responses)
    model = _MultiVariantStubModel(responses)
    rec = TrOCRRecognizer(TrOCRConfig(num_beams=4), processor=proc, model=model)

    orig_line = RecognizedLine(
        line_id="s1_p001_l001",
        sheet_id="s1",
        question_id="Q1",
        page_number=1,
        bbox=BoundingBox(x1=10, y1=10, x2=290, y2=58),
        crop_path=str(crop_path),
        text="Machine patents",
        line_confidence=0.68,
        word_confidences=[
            WordConfidence(word="Machine", raw_prob=0.95, is_uncertain=False, token_indices=[0]),
            WordConfidence(word="patents", raw_prob=0.45, is_uncertain=True, token_indices=[1]),
        ],
        reprocessed=False,
        needs_ocr_review=True,
    )

    updated = rerecognize_line_with_fallback(orig_line, recognizer=rec, max_attempts=2)
    assert updated.reprocessed is True
    assert updated.text == "Machine patterns"
    assert updated.needs_ocr_review is False

    ans = RecognizedAnswer(
        student_id="stu1",
        sheet_id="s1",
        question_id="Q1",
        page_numbers=[1],
        lines=[orig_line],
        full_text=orig_line.text,
        char_spans=[
            CharSpanMapping(
                start_char=0,
                end_char=len(orig_line.text),
                line_id=orig_line.line_id,
                page_number=1,
                bbox=orig_line.bbox,
            )
        ],
        uncertain_words=["patents"],
        review_status=ReviewStatus.NEEDS_REVIEW,
    )
    refreshed = rerecognize_answer_lines(ans, recognizer=rec, max_attempts=2)
    assert refreshed.full_text == "Machine patterns"
    assert refreshed.uncertain_words == []
    assert refreshed.review_status == ReviewStatus.PENDING


def test_cross_stage_verification_gate_flags_fuzzy_ocr_conflict_and_auto_approves() -> None:
    rubric = QuestionRubric(
        question_id="Q1",
        question_text="Explain Machine Learning.",
        reference_answer="Machine learning identifies patterns from data.",
        max_marks=2.0,
        criteria=[
            RubricCriterion(
                criterion_id="C1",
                description="Identifies patterns from data",
                max_marks=2.0,
                keywords=["patterns", "data"],
            )
        ],
    )

    bbox = BoundingBox(x1=0, y1=0, x2=300, y2=40)
    noisy_line = RecognizedLine(
        line_id="l_003",
        sheet_id="sh1",
        question_id="Q1",
        page_number=1,
        bbox=bbox,
        text="Machine learning identifies patents from data.",
        line_confidence=0.72,
        word_confidences=[
            WordConfidence(word="Machine", raw_prob=0.98, calibrated_error_prob=0.05, is_uncertain=False),
            WordConfidence(word="patents", raw_prob=0.49, calibrated_error_prob=0.62, is_uncertain=True),
            WordConfidence(word="data.", raw_prob=0.97, calibrated_error_prob=0.04, is_uncertain=False),
        ],
        needs_ocr_review=True,
    )
    noisy_ans = RecognizedAnswer(
        student_id="stu1",
        sheet_id="sh1",
        question_id="Q1",
        page_numbers=[1],
        lines=[noisy_line],
        full_text=noisy_line.text,
        uncertain_words=["patents"],
        review_status=ReviewStatus.NEEDS_REVIEW,
    )
    ev = [
        CriterionEvaluation(
            criterion_id="C1",
            status=CriterionSupportStatus.NOT_ESTABLISHED,
            nli_result=NLIResult(
                entailment_prob=0.84,
                neutral_prob=0.12,
                contradiction_prob=0.04,
                predicted_status=CriterionSupportStatus.SUPPORTED,
            ),
            evidence_matches=[
                EvidenceMatch(
                    line_id="l_003",
                    page_number=1,
                    bbox=bbox,
                    sentence_text="Machine learning identifies patents from data.",
                    similarity_score=0.68,
                )
            ],
            evidence_quote="Machine learning identifies patents from data.",
            explanation="Evaluator flagged corrupted term.",
        )
    ]

    q_score, decision = score_question_with_gate(
        rubric, ev, student_id="stu1", sheet_id="sh1", recognized_answer=noisy_ans
    )
    assert decision.needs_review is True
    assert decision.ocr_trigger_count >= 1
    assert decision.conflict_trigger_count >= 1
    assert any("patents" in r and "patterns" in r and "l_003" in r for r in q_score.review_reasons)
    assert q_score.review_status == ReviewStatus.NEEDS_REVIEW

    # Raising calibrated threshold above 0.62 stops OCR review trigger under calibrated-only mode
    strict_gate = VerificationGateConfig(
        calibrated_error_prob_threshold=0.90,
        use_calibrated_threshold_only=True,
        flag_nli_llm_disagreement=False,
        flag_borderline_partial_credit=False,
    )
    _, strict_dec = score_question_with_gate(
        rubric, ev, student_id="stu1", sheet_id="sh1", recognized_answer=noisy_ans, gate_config=strict_gate
    )
    assert strict_dec.needs_review is False

    # Clean, high-confidence, NLI-consistent SUPPORTED answer auto-approves
    clean_line = noisy_line.model_copy(
        update={
            "text": "Machine learning identifies patterns from data.",
            "word_confidences": [
                WordConfidence(word="patterns", raw_prob=0.99, calibrated_error_prob=0.02, is_uncertain=False)
            ],
            "needs_ocr_review": False,
        }
    )
    clean_ans = noisy_ans.model_copy(
        update={"lines": [clean_line], "uncertain_words": [], "review_status": ReviewStatus.PENDING}
    )
    clean_ev = [
        ev[0].model_copy(update={"status": CriterionSupportStatus.SUPPORTED, "evidence_quote": clean_line.text})
    ]
    clean_score, clean_dec = score_question_with_gate(
        rubric, clean_ev, student_id="stu1", sheet_id="sh1", recognized_answer=clean_ans
    )
    assert clean_dec.needs_review is False
    assert clean_score.review_status == ReviewStatus.AUTO_APPROVED
    assert clean_score.awarded_marks == pytest.approx(2.0)
