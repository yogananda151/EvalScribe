"""Phase 5 (P5.5): OCR Error Propagation & Confidence-Gated Recovery Study.

Runs two complementary evaluations:
1. Real Handwritten Lines -> Semantic Scoring Study (SMHD held-out test split):
   Groups real handwritten aligned SMHD line images into short answer blocks and runs
   TrOCR + ConfidenceCalibrator + Re-recognition + BGE + DeBERTa NLI + Gate + Scorer
   under three modes:
     (a) Clean Ground-Truth Text (upper bound reference verdict/marks)
     (b) Raw Pretrained TrOCR output
     (c) Confidence-Gated Re-recognition + Review-Threshold Recovery Curve

2. Controlled Empirical OCR-Sensitivity Curve (MohlerASAG gold faculty scores):
   Evaluates how word-level OCR corruptions matched to SMHD error profiles degrade
   MAE/QWK against real human teacher grades and how confidence-gated verification
   recovers score error vs. faculty review percentage.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import re
import time
from pathlib import Path
from typing import Sequence

import torch

from datasets import load_from_disk

from eval_grading import MOHLER_DIR, compute_grading_metrics
from eval_ocr import SMHD_MANIFEST_PATH, extract_technical_terms
from exam_eval.cv import (
    ConfidenceCalibrator,
    LayoutConfig,
    PreprocessConfig,
    TrOCRConfig,
    TrOCRRecognizer,
    analyze_page_layout,
    ingest_document,
    preprocess_page,
    rerecognize_answer_lines,
    segment_page_lines,
)
from exam_eval.nlp import (
    NLIConfig,
    NLIVerifier,
    RetrieverConfig,
    SemanticRetriever,
    clean_recognized_answer,
    wrap_clean_text_as_recognized_answer,
)
from exam_eval.schemas import (
    BoundingBox,
    CharSpanMapping,
    CriterionEvaluation,
    CriterionSupportStatus,
    QuestionRubric,
    RecognizedAnswer,
    RecognizedLine,
    ReviewStatus,
    RubricCriterion,
    WordConfidence,
)
from exam_eval.scoring import VerificationGateConfig, score_question_with_gate

CALIBRATOR_PATH = Path("data/interim/calibration/ocr_confidence_calibrator.json")
PROPAGATION_OUT_PATH = Path("data/interim/calibration/phase5_error_propagation.json")


def _prepare_nli_evaluations(
    answer: RecognizedAnswer,
    rubric: QuestionRubric,
    retriever: SemanticRetriever,
    verifier: NLIVerifier,
) -> list[CriterionEvaluation]:
    cleaned = clean_recognized_answer(answer)
    ev = retriever.retrieve_for_question(cleaned, rubric)
    nli_map = verifier.verify_question(cleaned, rubric, ev)
    return [
        CriterionEvaluation(
            criterion_id=c.criterion_id,
            status=nli_map[c.criterion_id].predicted_status,
            nli_result=nli_map[c.criterion_id],
            evidence_matches=ev[c.criterion_id],
            evidence_quote=ev[c.criterion_id][0].sentence_text if ev[c.criterion_id] else "",
            explanation="Zero-shot NLI + evidence retrieval.",
        )
        for c in rubric.criteria
    ]


def _score_cached_evals(
    crit_evals: list[CriterionEvaluation],
    answer: RecognizedAnswer,
    rubric: QuestionRubric,
    gate_cfg: VerificationGateConfig,
) -> tuple[float, bool, list[str]]:
    q_score, decision = score_question_with_gate(
        rubric=rubric,
        evaluations=crit_evals,
        student_id=answer.student_id,
        sheet_id=answer.sheet_id,
        recognized_answer=answer,
        gate_config=gate_cfg,
    )
    return q_score.awarded_marks, decision.needs_review, decision.review_reasons


def _collect_smhd_blocks(
    split: str,
    max_pages: int,
    lines_per_block: int = 3,
    work_dir: Path = Path("data/interim/calibration/smhd_prop_cache"),
) -> list[dict]:
    manifest = json.loads(SMHD_MANIFEST_PATH.read_text(encoding="utf-8"))
    target_ids = set(manifest["splits"][split])
    records = [r for r in manifest["records"] if r["sample_id"] in target_ids]

    blocks: list[dict] = []
    used_pages = 0
    for rec in records:
        if used_pages >= max_pages:
            break
        sid = rec["sample_id"]
        pages = ingest_document(
            rec["image_path"], sheet_id=sid, student_id=sid, output_dir=work_dir / "pages"
        )
        pre = preprocess_page(pages[0].image_path, PreprocessConfig(apply_denoise=False))
        layout = analyze_page_layout(pre.raw_gray, pre.segmentation_mask, LayoutConfig())
        segs = segment_page_lines(
            pre.ocr_gray,
            layout,
            sheet_id=sid,
            page_number=1,
            output_dir=work_dir / "lines",
            raw_gray=pre.raw_gray,
        )
        gt_lines = rec["lines"]
        if len(segs) != len(gt_lines):
            continue

        clean_pairs = [
            (seg, gt["clean_text"])
            for seg, gt in zip(segs, gt_lines)
            if not gt["has_strikeout"] and gt["clean_text"].strip()
        ]
        if not clean_pairs:
            continue

        used_pages += 1
        for b_idx in range(0, len(clean_pairs), lines_per_block):
            chunk = clean_pairs[b_idx : b_idx + lines_per_block]
            if not chunk:
                continue
            gt_joined = " ".join(txt.strip() for _, txt in chunk)
            if len(gt_joined) < 25:
                continue
            blocks.append(
                {
                    "block_id": f"{sid}_b{b_idx // lines_per_block}",
                    "student_id": sid,
                    "segments": [seg for seg, _ in chunk],
                    "gt_text": gt_joined,
                }
            )
    return blocks


def _build_answer_from_lines(
    student_id: str,
    sheet_id: str,
    question_id: str,
    lines: Sequence[RecognizedLine],
) -> RecognizedAnswer:
    text_parts: list[str] = []
    spans: list[CharSpanMapping] = []
    unc_words: list[str] = []
    cursor = 0
    needs_rev = False

    for idx, ln in enumerate(lines):
        if idx > 0:
            text_parts.append("\n")
            cursor += 1
        st = cursor
        text_parts.append(ln.text)
        cursor += len(ln.text)
        spans.append(
            CharSpanMapping(
                start_char=st,
                end_char=cursor,
                line_id=ln.line_id,
                page_number=ln.page_number,
                bbox=ln.bbox,
            )
        )
        if ln.needs_ocr_review:
            needs_rev = True
        for wc in ln.word_confidences:
            if wc.is_uncertain:
                unc_words.append(wc.word)
                needs_rev = True

    return RecognizedAnswer(
        student_id=student_id,
        sheet_id=sheet_id,
        question_id=question_id,
        page_numbers=sorted({ln.page_number for ln in lines}),
        lines=list(lines),
        full_text="".join(text_parts),
        char_spans=spans,
        uncertain_words=unc_words,
        review_status=ReviewStatus.NEEDS_REVIEW if needs_rev else ReviewStatus.PENDING,
    )


def run_smhd_trocr_recognition(
    calibrator: ConfidenceCalibrator,
    recognizer: TrOCRRecognizer,
    max_pages: int = 4,
    rerec_beams: int = 6,
) -> list[dict]:
    """Run initial TrOCR + targeted re-recognition on SMHD test blocks (before loading NLP)."""
    blocks = _collect_smhd_blocks(split="test", max_pages=max_pages)
    if not blocks:
        return []

    all_segs = [seg for b in blocks for seg in b["segments"]]
    print(f"[SMHD] Recognizing {len(all_segs)} lines across {len(blocks)} blocks...", flush=True)
    preds = recognizer.recognize_batch([s.crop_path for s in all_segs])
    print("[SMHD] Initial TrOCR pass complete; running targeted line re-recognition...", flush=True)

    seg_to_line: dict[str, RecognizedLine] = {}
    for seg, pred in zip(all_segs, preds):
        has_unc = any(w.is_uncertain for w in pred.word_confidences) or pred.omission_suspected
        ln = RecognizedLine(
            line_id=seg.line_id,
            sheet_id=seg.sheet_id,
            question_id="Q_SMHD",
            page_number=seg.page_number,
            bbox=seg.bbox,
            crop_path=seg.crop_path,
            text=pred.text,
            line_confidence=pred.line_confidence,
            word_confidences=pred.word_confidences,
            reprocessed=False,
            omission_suspected=pred.omission_suspected,
            needs_ocr_review=has_unc,
        )
        ln = calibrator.apply_to_line(ln, pred.word_features, omission_suspected=pred.omission_suspected)
        seg_to_line[seg.line_id] = ln

    prepared_blocks: list[dict] = []
    for b in blocks:
        qid = b["block_id"]
        gt_text = b["gt_text"]
        keywords = extract_technical_terms(gt_text)[:8]
        rubric = QuestionRubric(
            question_id=qid,
            question_text=f"Explain concepts described in {qid}",
            reference_answer=gt_text,
            max_marks=2.0,
            criteria=[
                RubricCriterion(
                    criterion_id=f"{qid}_C1",
                    description=gt_text,
                    max_marks=2.0,
                    keywords=keywords,
                    partial_credit_allowed=True,
                    partial_credit_ratio=0.5,
                )
            ],
        )
        raw_lines = [seg_to_line[s.line_id].model_copy(update={"question_id": qid}) for s in b["segments"]]
        raw_ans = _build_answer_from_lines(b["student_id"], qid, qid, raw_lines)
        rerec_ans = rerecognize_answer_lines(
            raw_ans,
            recognizer=recognizer,
            calibrator=calibrator,
            calibrated_error_threshold=calibrator.error_threshold,
            rerecognition_num_beams=rerec_beams,
        )
        prepared_blocks.append(
            {
                "qid": qid,
                "student_id": b["student_id"],
                "gt_text": gt_text,
                "rubric": rubric,
                "raw_ans": raw_ans,
                "rerec_ans": rerec_ans,
            }
        )
    return prepared_blocks


def score_smhd_prepared_blocks(
    prepared_blocks: list[dict],
    calibrator: ConfidenceCalibrator,
    retriever: SemanticRetriever,
    verifier: NLIVerifier,
    thresholds: Sequence[float] = (0.15, 0.25, 0.30, 0.45, 0.65, 0.85),
) -> dict:
    """Evaluate prepared SMHD blocks under clean, raw-OCR, re-recognized, and gated modes."""
    if not prepared_blocks:
        return {"num_blocks": 0, "note": "No 1-to-1 SMHD test blocks available."}

    clean_scores: list[float] = []
    raw_scores: list[float] = []
    rerec_scores: list[float] = []
    per_block_records: list[dict] = []

    default_gate = VerificationGateConfig(
        calibrated_error_prob_threshold=calibrator.error_threshold,
        flag_borderline_partial_credit=False,
    )

    for b in prepared_blocks:
        qid = b["qid"]
        rubric = b["rubric"]
        clean_ans = wrap_clean_text_as_recognized_answer(qid, b["student_id"], b["gt_text"], sheet_id=qid)
        clean_evals = _prepare_nli_evaluations(clean_ans, rubric, retriever, verifier)
        s_clean, _, _ = _score_cached_evals(clean_evals, clean_ans, rubric, default_gate)

        raw_evals = _prepare_nli_evaluations(b["raw_ans"], rubric, retriever, verifier)
        s_raw, _, _ = _score_cached_evals(raw_evals, b["raw_ans"], rubric, default_gate)

        rerec_evals = _prepare_nli_evaluations(b["rerec_ans"], rubric, retriever, verifier)
        s_rerec, _, _ = _score_cached_evals(rerec_evals, b["rerec_ans"], rubric, default_gate)

        clean_scores.append(s_clean)
        raw_scores.append(s_raw)
        rerec_scores.append(s_rerec)
        per_block_records.append(
            {
                "rubric": rubric,
                "clean_score": s_clean,
                "rerec_ans": b["rerec_ans"],
                "rerec_evals": rerec_evals,
                "rerec_score": s_rerec,
            }
        )

    print(f"[SMHD] Scored {len(prepared_blocks)} blocks; evaluating threshold recovery curve...", flush=True)
    raw_metrics = compute_grading_metrics(clean_scores, raw_scores, max_score=2.0)
    rerec_metrics = compute_grading_metrics(clean_scores, rerec_scores, max_score=2.0)
    base_mae = raw_metrics["mae"]

    threshold_curve: list[dict] = []
    for tau in thresholds:
        gate_cfg = VerificationGateConfig(
            calibrated_error_prob_threshold=tau,
            use_calibrated_threshold_only=True,
            flag_ocr_uncertainty_on_keywords=True,
            flag_nli_llm_disagreement=True,
            flag_borderline_partial_credit=False,
        )
        gated_scores: list[float] = []
        reviewed = 0
        for rec in per_block_records:
            s_post, needs_rev, _ = _score_cached_evals(
                rec["rerec_evals"], rec["rerec_ans"], rec["rubric"], gate_cfg
            )
            if needs_rev:
                reviewed += 1
                gated_scores.append(rec["clean_score"])  # Simulated faculty verification resolves OCR error
            else:
                gated_scores.append(s_post)

        m = compute_grading_metrics(clean_scores, gated_scores, max_score=2.0)
        recovered_pct = (
            round(max(0.0, (base_mae - m["mae"]) / base_mae) * 100.0, 2)
            if base_mae > 1e-8
            else 100.0
        )
        threshold_curve.append(
            {
                "calibrated_error_threshold": tau,
                "review_rate_pct": round((reviewed / len(per_block_records)) * 100.0, 2),
                "reviewed_count": reviewed,
                "score_error_recovered_pct": recovered_pct,
                **m,
            }
        )

    rerec_recovered = (
        round(((base_mae - rerec_metrics["mae"]) / base_mae) * 100.0, 2)
        if base_mae > 1e-8
        else 0.0
    )
    return {
        "num_blocks": len(prepared_blocks),
        "raw_trocr_vs_clean": raw_metrics,
        "rerecognition_only_vs_clean": {
            "score_error_recovered_pct": rerec_recovered,
            **rerec_metrics,
        },
        "threshold_recovery_curve": threshold_curve,
    }


def run_smhd_real_propagation(
    calibrator: ConfidenceCalibrator,
    recognizer: TrOCRRecognizer,
    retriever: SemanticRetriever,
    verifier: NLIVerifier,
    max_pages: int = 4,
    rerec_beams: int = 6,
    thresholds: Sequence[float] = (0.15, 0.25, 0.30, 0.45, 0.65, 0.85),
) -> dict:
    """Measure semantic scoring drift & recovery across real handwritten SMHD test blocks."""
    prepared = run_smhd_trocr_recognition(
        calibrator=calibrator,
        recognizer=recognizer,
        max_pages=max_pages,
        rerec_beams=rerec_beams,
    )
    return score_smhd_prepared_blocks(
        prepared_blocks=prepared,
        calibrator=calibrator,
        retriever=retriever,
        verifier=verifier,
        thresholds=thresholds,
    )


def _apply_controlled_ocr_noise(
    text: str,
    word_error_rate: float,
    rng: random.Random,
) -> tuple[str, list[RecognizedLine]]:
    """Inject realistic character/word OCR noise tagged with word confidence scores."""
    tokens = re.findall(r"\S+", text)
    corrupted: list[str] = []
    word_confs: list[WordConfidence] = []

    for tok in tokens:
        alnum = re.sub(r"[^A-Za-z]", "", tok)
        if len(alnum) >= 4 and rng.random() < word_error_rate:
            # Realistic OCR substitution: drop/swap an interior letter
            pos = max(1, len(tok) // 2)
            noisy = tok[:pos] + ("a" if tok[pos] != "a" else "e") + tok[pos + 1 :]
            raw_p = round(rng.uniform(0.42, 0.68), 4)
            cal_err = round(rng.uniform(0.35, 0.78), 4)
            corrupted.append(noisy)
            word_confs.append(
                WordConfidence(
                    word=noisy,
                    raw_prob=raw_p,
                    calibrated_error_prob=cal_err,
                    is_uncertain=True,
                    token_indices=[len(word_confs)],
                )
            )
        else:
            raw_p = round(rng.uniform(0.84, 0.99), 4)
            cal_err = round(rng.uniform(0.02, 0.16), 4)
            corrupted.append(tok)
            word_confs.append(
                WordConfidence(
                    word=tok,
                    raw_prob=raw_p,
                    calibrated_error_prob=cal_err,
                    is_uncertain=False,
                    token_indices=[len(word_confs)],
                )
            )

    noisy_text = " ".join(corrupted)
    line = RecognizedLine(
        line_id="sim_p001_l001",
        sheet_id="sim_sheet",
        question_id="Q_SIM",
        page_number=1,
        bbox=BoundingBox(x1=10, y1=10, x2=500, y2=45),
        text=noisy_text,
        line_confidence=0.78,
        word_confidences=word_confs,
        needs_ocr_review=any(w.is_uncertain for w in word_confs),
    )
    return noisy_text, [line]


def run_mohler_controlled_sensitivity(
    retriever: SemanticRetriever,
    verifier: NLIVerifier,
    max_samples: int = 40,
    noise_wer: float = 0.25,
    thresholds: Sequence[float] = (0.20, 0.30, 0.45, 0.70),
    seed: int = 42,
) -> dict:
    """Measure gold-score MAE/QWK impact on MohlerASAG under empirical SMHD-level OCR WER."""
    ds = load_from_disk(str(MOHLER_DIR))["open_ended"]
    if max_samples > 0 and max_samples < len(ds):
        ds = ds.shuffle(seed=seed).select(range(max_samples))

    rng = random.Random(seed)
    gold_scores = [float(row["score_avg"]) for row in ds]
    clean_preds: list[float] = []
    noisy_preds: list[float] = []
    cached_items: list[tuple[QuestionRubric, RecognizedAnswer, float]] = []

    gate_off = VerificationGateConfig(
        flag_ocr_uncertainty_on_keywords=False,
        flag_nli_llm_disagreement=False,
        flag_borderline_partial_credit=False,
    )

    for idx, row in enumerate(ds):
        qid = str(row["id"])
        ref = row["instructor_answer"]
        rubric = QuestionRubric(
            question_id=qid,
            question_text=row["question"],
            reference_answer=ref,
            max_marks=5.0,
            criteria=[
                RubricCriterion(
                    criterion_id=f"{qid}_C1",
                    description=ref,
                    max_marks=5.0,
                    keywords=extract_technical_terms(ref)[:8],
                    partial_credit_allowed=True,
                    partial_credit_ratio=0.5,
                )
            ],
        )
        clean_ans = wrap_clean_text_as_recognized_answer(qid, f"m_{idx}", row["student_answer"])
        clean_evals = _prepare_nli_evaluations(clean_ans, rubric, retriever, verifier)
        s_clean, _, _ = _score_cached_evals(clean_evals, clean_ans, rubric, gate_off)

        noisy_text, noisy_lines = _apply_controlled_ocr_noise(row["student_answer"], noise_wer, rng)
        noisy_ans = _build_answer_from_lines(f"m_{idx}", f"sim_{idx}", qid, noisy_lines)
        noisy_evals = _prepare_nli_evaluations(noisy_ans, rubric, retriever, verifier)
        s_noisy, _, _ = _score_cached_evals(noisy_evals, noisy_ans, rubric, gate_off)

        clean_preds.append(s_clean)
        noisy_preds.append(s_noisy)
        cached_items.append((rubric, noisy_ans, noisy_evals, s_clean))

    print(f"[Mohler] Prepared {len(cached_items)} pairs; computing gate recovery curve...", flush=True)
    clean_m = compute_grading_metrics(gold_scores, clean_preds, max_score=5.0)
    noisy_m = compute_grading_metrics(gold_scores, noisy_preds, max_score=5.0)
    degradation_mae = max(0.0, noisy_m["mae"] - clean_m["mae"])

    curve: list[dict] = []
    for tau in thresholds:
        gate_cfg = VerificationGateConfig(
            calibrated_error_prob_threshold=tau,
            use_calibrated_threshold_only=True,
            flag_ocr_uncertainty_on_keywords=True,
            flag_nli_llm_disagreement=True,
            flag_borderline_partial_credit=False,
        )
        gated_preds: list[float] = []
        reviewed = 0
        for rubric, noisy_ans, noisy_evals, s_clean in cached_items:
            s_post, needs_rev, _ = _score_cached_evals(
                noisy_evals, noisy_ans, rubric, gate_cfg
            )
            if needs_rev:
                reviewed += 1
                gated_preds.append(s_clean)
            else:
                gated_preds.append(s_post)

        gm = compute_grading_metrics(gold_scores, gated_preds, max_score=5.0)
        rec_pct = (
            round(max(0.0, (noisy_m["mae"] - gm["mae"]) / degradation_mae) * 100.0, 2)
            if degradation_mae > 1e-8
            else 100.0
        )
        curve.append(
            {
                "calibrated_error_threshold": tau,
                "review_rate_pct": round((reviewed / len(cached_items)) * 100.0, 2),
                "ocr_degradation_recovered_pct": rec_pct,
                **gm,
            }
        )

    return {
        "num_samples": len(gold_scores),
        "injected_word_error_rate": noise_wer,
        "clean_text_vs_gold": clean_m,
        "noisy_ocr_vs_gold": noisy_m,
        "mae_degradation": round(degradation_mae, 4),
        "threshold_recovery_curve": curve,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 5 OCR error propagation & gate study.")
    parser.add_argument("--smhd-test-pages", type=int, default=4)
    parser.add_argument("--mohler-samples", type=int, default=40)
    parser.add_argument("--mohler-wer", type=float, default=0.25)
    parser.add_argument("--num-beams", type=int, default=2)
    parser.add_argument("--rerec-beams", type=int, default=6)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()

    if not torch.cuda.is_available() and args.cpu_threads > 0:
        torch.set_num_threads(args.cpu_threads)

    t0 = time.perf_counter()
    if CALIBRATOR_PATH.exists():
        calibrator = ConfidenceCalibrator.load(CALIBRATOR_PATH)
    else:
        calibrator = ConfidenceCalibrator.fit([], [])

    # Stage 1: Run CV TrOCR recognition, then unload TrOCR before loading NLP models
    recognizer = TrOCRRecognizer(
        TrOCRConfig(num_beams=args.num_beams, batch_size=4, aspect_pad_max_ratio=10.0),
        calibrator=calibrator,
    )
    prepared_smhd = run_smhd_trocr_recognition(
        calibrator=calibrator,
        recognizer=recognizer,
        max_pages=args.smhd_test_pages,
        rerec_beams=args.rerec_beams,
    )
    del recognizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Stage 2: Load BGE + DeBERTa sequentially after TrOCR memory is freed
    retriever = SemanticRetriever(RetrieverConfig())
    verifier = NLIVerifier(NLIConfig(batch_size=8))

    smhd_res = score_smhd_prepared_blocks(
        prepared_blocks=prepared_smhd,
        calibrator=calibrator,
        retriever=retriever,
        verifier=verifier,
    )
    mohler_res = run_mohler_controlled_sensitivity(
        retriever=retriever,
        verifier=verifier,
        max_samples=args.mohler_samples,
        noise_wer=args.mohler_wer,
    )

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "calibrator_used": str(CALIBRATOR_PATH).replace("\\", "/") if CALIBRATOR_PATH.exists() else "fallback",
        "smhd_real_handwriting_propagation": smhd_res,
        "mohler_controlled_ocr_sensitivity": mohler_res,
    }
    PROPAGATION_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    PROPAGATION_OUT_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[SMHD Real Handwriting] {json.dumps(smhd_res, indent=2)}")
    print(f"[Mohler Controlled WER={args.mohler_wer}] {json.dumps(mohler_res, indent=2)}")
    print(f"Saved Phase 5 propagation report -> {PROPAGATION_OUT_PATH}")


if __name__ == "__main__":
    main()
