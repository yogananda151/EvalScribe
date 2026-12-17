"""Phase 5 (P5.2): Fit and evaluate OCR word confidence calibration on aligned SMHD lines.

Extracts word-level TrOCR uncertainty features on clean 1-to-1 aligned SMHD validation
lines (excluding strikeouts), aligns decoded tokens against human ground-truth lines
to label word recognition errors (y_err in {0, 1}), fits ConfidenceCalibrator on the
validation fold, and evaluates Expected Calibration Error (ECE), Brier score, AUROC, and
AUPRC on strictly held-out test pages.
"""

from __future__ import annotations

import argparse
import difflib
import json
import re
import time
from pathlib import Path
from typing import Sequence

from eval_ocr import SMHD_MANIFEST_PATH, collect_aligned_smhd_lines
from exam_eval.cv import (
    ConfidenceCalibrator,
    TrOCRConfig,
    TrOCRRecognizer,
    WordConfidenceFeatures,
    compute_calibration_metrics,
)

CALIBRATION_OUT_DIR = Path("data/interim/calibration")
CALIBRATOR_ARTIFACT_PATH = CALIBRATION_OUT_DIR / "ocr_confidence_calibrator.json"
CALIBRATION_REPORT_PATH = CALIBRATION_OUT_DIR / "phase5_calibration_report.json"


def _norm_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def label_predicted_words_against_gt(
    pred_features: Sequence[WordConfidenceFeatures],
    gt_text: str,
) -> list[tuple[WordConfidenceFeatures, int]]:
    """Align predicted word features against normalized GT tokens (1 = OCR error, 0 = match)."""
    gt_tokens = _norm_words(gt_text)

    kept_feats: list[WordConfidenceFeatures] = []
    pred_norm: list[str] = []
    for wf in pred_features:
        tok = "".join(_norm_words(wf.word))
        if tok:
            kept_feats.append(wf)
            pred_norm.append(tok)

    if not kept_feats:
        return []
    if not gt_tokens:
        return [(wf, 1) for wf in kept_feats]

    matcher = difflib.SequenceMatcher(None, pred_norm, gt_tokens)
    labels = [1] * len(kept_feats)
    for tag, i1, i2, _j1, _j2 in matcher.get_opcodes():
        if tag == "equal":
            for i in range(i1, i2):
                labels[i] = 0

    return list(zip(kept_feats, labels))


def collect_word_calibration_dataset(
    split: str,
    max_pages: int,
    recognizer: TrOCRRecognizer,
    manifest_path: Path = SMHD_MANIFEST_PATH,
) -> tuple[list[WordConfidenceFeatures], list[int], int]:
    """Run TrOCR on aligned SMHD crops and collect word features + binary error labels."""
    samples = collect_aligned_smhd_lines(
        manifest_path=manifest_path,
        split=split,
        max_pages=max_pages,
        exclude_strikeouts=True,
    )
    if not samples:
        raise RuntimeError(f"No 1-to-1 aligned SMHD lines found for split='{split}'.")

    imgs = [s["variants"]["clahe"] for s in samples]
    preds = recognizer.recognize_batch(imgs)

    all_feats: list[WordConfidenceFeatures] = []
    all_labels: list[int] = []
    for sample, pred in zip(samples, preds):
        paired = label_predicted_words_against_gt(pred.word_features, sample["gt_text"])
        for wf, err_lbl in paired:
            all_feats.append(wf)
            all_labels.append(err_lbl)

    return all_feats, all_labels, len(samples)


def run_calibration_experiment(
    fit_pages: int = 4,
    eval_pages: int = 4,
    num_beams: int = 4,
    error_threshold: float = 0.30,
) -> dict:
    """Fit calibrator on SMHD val split and validate ECE/AUROC on held-out SMHD test split."""
    t0 = time.perf_counter()
    recognizer = TrOCRRecognizer(
        TrOCRConfig(num_beams=num_beams, batch_size=4, aspect_pad_max_ratio=10.0)
    )

    fit_feats, fit_labels, fit_lines = collect_word_calibration_dataset(
        split="val", max_pages=fit_pages, recognizer=recognizer
    )
    eval_feats, eval_labels, eval_lines = collect_word_calibration_dataset(
        split="test", max_pages=eval_pages, recognizer=recognizer
    )

    X_fit = [f.to_feature_vector() for f in fit_feats]
    X_eval = [f.to_feature_vector() for f in eval_feats]

    # Single-feature logistic baseline (Platt scaling on 1 - min_prob) vs. full 7-feature calibrator
    X_fit_1d = [[row[0]] for row in X_fit]
    platt_base = ConfidenceCalibrator.fit(X_fit_1d, fit_labels, error_threshold=error_threshold)
    # Pad weights to 7 features so predict_error_prob remains compatible on feature 0 only
    platt_probs = []
    for f in eval_feats:
        vec0 = f.to_feature_vector()[0]
        mu0, sd0, w0 = platt_base.scaler_mean[0], platt_base.scaler_scale[0], platt_base.weights[0]
        z = platt_base.bias + ((vec0 - mu0) / (sd0 if abs(sd0) > 1e-8 else 1.0)) * w0
        platt_probs.append(1.0 / (1.0 + pow(2.718281828, -max(-30.0, min(30.0, z)))))

    full_cal = ConfidenceCalibrator.fit(X_fit, fit_labels, error_threshold=error_threshold)
    raw_err_probs = [1.0 - f.min_prob for f in eval_feats]
    cal_err_probs = [full_cal.predict_error_prob(f) for f in eval_feats]

    CALIBRATOR_ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    full_cal.save(CALIBRATOR_ARTIFACT_PATH)

    report = {
        "fit_split": "val",
        "eval_split": "test",
        "fit_pages": fit_pages,
        "eval_pages": eval_pages,
        "fit_lines": fit_lines,
        "eval_lines": eval_lines,
        "fit_words": len(fit_labels),
        "eval_words": len(eval_labels),
        "num_beams": num_beams,
        "error_threshold": error_threshold,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "calibrator_path": str(CALIBRATOR_ARTIFACT_PATH).replace("\\", "/"),
        "metrics_on_fit_val": {
            "raw_1_minus_min_prob": compute_calibration_metrics(
                fit_labels, [1.0 - f.min_prob for f in fit_feats]
            ),
            "calibrated_logistic_7f": compute_calibration_metrics(
                fit_labels, [full_cal.predict_error_prob(f) for f in fit_feats]
            ),
        },
        "metrics_on_heldout_test": {
            "raw_1_minus_min_prob": compute_calibration_metrics(eval_labels, raw_err_probs),
            "platt_1d_min_prob": compute_calibration_metrics(eval_labels, platt_probs),
            "calibrated_logistic_7f": compute_calibration_metrics(eval_labels, cal_err_probs),
        },
    }

    CALIBRATION_REPORT_PATH.write_text(json.dumps(report, indent=2), encoding="utf-8")
    raw_m = report["metrics_on_heldout_test"]["raw_1_minus_min_prob"]
    cal_m = report["metrics_on_heldout_test"]["calibrated_logistic_7f"]
    print(
        f"[Held-out SMHD test n_words={cal_m['n']} err_rate={cal_m['error_rate']}] "
        f"Raw(1-p): ECE={raw_m['ece']:.4f} Brier={raw_m['brier']:.4f} AUROC={raw_m['auroc']:.4f} | "
        f"Calibrated(7f): ECE={cal_m['ece']:.4f} Brier={cal_m['brier']:.4f} AUROC={cal_m['auroc']:.4f}"
    )
    print(f"Saved calibrator -> {CALIBRATOR_ARTIFACT_PATH}")
    print(f"Saved report     -> {CALIBRATION_REPORT_PATH}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit & validate OCR word confidence calibrator.")
    parser.add_argument("--fit-pages", type=int, default=4)
    parser.add_argument("--eval-pages", type=int, default=4)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--error-threshold", type=float, default=0.30)
    args = parser.parse_args()

    run_calibration_experiment(
        fit_pages=args.fit_pages,
        eval_pages=args.eval_pages,
        num_beams=args.num_beams,
        error_threshold=args.error_threshold,
    )


if __name__ == "__main__":
    main()
