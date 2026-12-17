"""Phase 5 (P5.1, P5.2, P5.3): OCR word confidence features, calibration, and re-recognition.

Bridges raw TrOCR token transition scores with:
- Word-level uncertainty features (min_prob, mean_prob, entropy, beam margin, ink-to-text ratio)
- Interpretable logistic/temperature-scaled error-probability calibration (ECE & AUROC)
- Targeted line re-recognition (preprocessing variants + num_beams=6 + whitespace-gap splitting)
"""

from __future__ import annotations

import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
from PIL import Image

from exam_eval.schemas import (
    CharSpanMapping,
    RecognizedAnswer,
    RecognizedLine,
    ReviewStatus,
    WordConfidence,
)
from .preprocess import apply_clahe, build_ablation_variants, to_grayscale

if TYPE_CHECKING:
    from .trocr_recognizer import TrOCRRecognizer


FEATURE_NAMES: tuple[str, ...] = (
    "one_minus_min_prob",
    "one_minus_mean_prob",
    "max_entropy",
    "one_minus_min_margin",
    "norm_subwords",
    "has_non_alpha",
    "short_token_flag",
)


@dataclass
class LineInkStats:
    """Visual ink-footprint metrics used to detect cropped or skipped TrOCR words."""

    width_px: int
    height_px: int
    ink_active_cols: int
    ink_span_width_px: int
    ink_pixel_ratio: float
    recognized_non_space_chars: int
    chars_per_100_ink_px: float
    omission_suspected: bool


@dataclass
class WordConfidenceFeatures:
    """Rich uncertainty feature vector extracted per recognized word."""

    word: str
    min_prob: float
    mean_prob: float
    max_entropy: float
    mean_entropy: float
    min_margin: float
    num_subwords: int
    word_len: int
    has_non_alpha: float
    chars_per_100_ink_px: float
    token_indices: list[int]

    def to_feature_vector(self) -> list[float]:
        """Convert into fixed-order numeric feature list for ConfidenceCalibrator."""
        return [
            1.0 - float(self.min_prob),
            1.0 - float(self.mean_prob),
            float(self.max_entropy),
            1.0 - float(self.min_margin),
            min(5.0, float(self.num_subwords)) / 5.0,
            float(self.has_non_alpha),
            1.0 if len(re.sub(r"[^A-Za-z0-9]", "", self.word)) <= 2 else 0.0,
        ]


def compute_line_ink_stats(
    image: Image.Image | np.ndarray | Path | str,
    recognized_text: str,
) -> LineInkStats:
    """Measure ink footprint vs. decoded character count to detect skipped words."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as pil_img:
            arr = np.asarray(pil_img.convert("L"), dtype=np.uint8)
    elif isinstance(image, Image.Image):
        arr = np.asarray(image.convert("L"), dtype=np.uint8)
    elif isinstance(image, np.ndarray):
        arr = to_grayscale(image)
    else:
        raise TypeError(f"Unsupported image input type: {type(image)}")

    h, w = arr.shape[:2]
    if h <= 0 or w <= 0:
        return LineInkStats(0, 0, 0, 0, 0.0, 0, 0.0, False)

    bg_level = float(np.percentile(arr, 90))
    ink_thresh = min(195.0, max(90.0, bg_level - 28.0))
    ink_mask = arr < ink_thresh

    col_has_ink = np.any(ink_mask, axis=0)
    active_cols = int(np.sum(col_has_ink))
    if active_cols > 0:
        xs = np.flatnonzero(col_has_ink)
        ink_span = int(xs[-1] - xs[0] + 1)
    else:
        ink_span = 0

    ink_ratio = float(np.mean(ink_mask))
    non_space = len(re.sub(r"\s+", "", recognized_text))
    chars_per_100 = (non_space * 100.0) / float(max(1, active_cols))

    # Flag wide ink spans that yielded abnormally sparse text (possible early EOS / skipped words)
    omission = active_cols >= 120 and (non_space <= 2 or chars_per_100 < 1.2)
    return LineInkStats(
        width_px=w,
        height_px=h,
        ink_active_cols=active_cols,
        ink_span_width_px=ink_span,
        ink_pixel_ratio=round(ink_ratio, 4),
        recognized_non_space_chars=non_space,
        chars_per_100_ink_px=round(chars_per_100, 3),
        omission_suspected=omission,
    )


def _fallback_step_entropy_and_margin(prob: float) -> tuple[float, float]:
    """Conservative entropy and margin proxy when full vocabulary logits are unavailable."""
    p = max(1e-7, min(1.0 - 1e-7, float(prob)))
    entropy = -(p * math.log(p) + (1.0 - p) * math.log(1.0 - p))
    margin = max(0.0, 2.0 * p - 1.0)
    return entropy, margin


def compute_step_logit_stats(
    scores: Sequence[Any] | None,
    beam_indices_row: Sequence[int] | None,
    row_idx: int,
    step_idx: int,
    fallback_prob: float,
) -> tuple[float, float]:
    """Compute Shannon entropy and top1-top2 probability margin for one decoded token."""
    if not scores or step_idx >= len(scores):
        return _fallback_step_entropy_and_margin(fallback_prob)

    try:
        import torch

        step_tensor = scores[step_idx]
        src_row = row_idx
        if beam_indices_row is not None and step_idx < len(beam_indices_row):
            b_idx = int(beam_indices_row[step_idx])
            if 0 <= b_idx < step_tensor.shape[0]:
                src_row = b_idx
        if src_row >= step_tensor.shape[0]:
            return _fallback_step_entropy_and_margin(fallback_prob)

        logits = step_tensor[src_row].float()
        log_probs = torch.log_softmax(logits, dim=-1)
        probs = torch.exp(log_probs)
        entropy = float(-torch.sum(probs * torch.clamp(log_probs, min=-30.0)).item())
        top2 = torch.topk(probs, k=min(2, probs.shape[-1])).values
        margin = float((top2[0] - top2[1]).item()) if top2.shape[0] >= 2 else float(top2[0].item())
        return max(0.0, entropy), max(0.0, min(1.0, margin))
    except Exception:
        return _fallback_step_entropy_and_margin(fallback_prob)


def extract_word_uncertainty_features(
    tokens: Sequence[str],
    token_probs: Sequence[float],
    token_entropies: Sequence[float] | None = None,
    token_margins: Sequence[float] | None = None,
    chars_per_100_ink_px: float = 4.0,
) -> list[WordConfidenceFeatures]:
    """Group RoBERTa 'Ġ' BPE subwords into rich per-word uncertainty feature vectors."""
    if token_entropies is None or token_margins is None:
        inferred = [_fallback_step_entropy_and_margin(p) for p in token_probs]
        entropies = [e for e, _ in inferred] if token_entropies is None else list(token_entropies)
        margins = [m for _, m in inferred] if token_margins is None else list(token_margins)
    else:
        entropies = list(token_entropies)
        margins = list(token_margins)

    groups: list[tuple[list[str], list[float], list[float], list[float], list[int]]] = []
    cur_chars: list[str] = []
    cur_probs: list[float] = []
    cur_ents: list[float] = []
    cur_margs: list[float] = []
    cur_idxs: list[int] = []

    for idx, (tok, prob, ent, marg) in enumerate(zip(tokens, token_probs, entropies, margins)):
        clean_p = max(0.0, min(1.0, float(prob)))
        starts_new_word = tok.startswith("Ġ") or tok.startswith(" ")
        stripped = tok.lstrip("Ġ ")

        if starts_new_word and cur_chars:
            groups.append((cur_chars, cur_probs, cur_ents, cur_margs, cur_idxs))
            cur_chars, cur_probs, cur_ents, cur_margs, cur_idxs = [], [], [], [], []

        if stripped:
            cur_chars.append(stripped)
            cur_probs.append(clean_p)
            cur_ents.append(max(0.0, float(ent)))
            cur_margs.append(max(0.0, min(1.0, float(marg))))
            cur_idxs.append(idx)

    if cur_chars:
        groups.append((cur_chars, cur_probs, cur_ents, cur_margs, cur_idxs))

    features: list[WordConfidenceFeatures] = []
    for chars, probs, ents, margs, idxs in groups:
        word_str = "".join(chars).strip()
        if not word_str:
            continue
        has_non_alpha = 1.0 if re.search(r"[^A-Za-z]", word_str) else 0.0
        features.append(
            WordConfidenceFeatures(
                word=word_str,
                min_prob=round(min(probs), 6),
                mean_prob=round(sum(probs) / len(probs), 6),
                max_entropy=round(max(ents), 6),
                mean_entropy=round(sum(ents) / len(ents), 6),
                min_margin=round(min(margs), 6),
                num_subwords=len(probs),
                word_len=len(word_str),
                has_non_alpha=has_non_alpha,
                chars_per_100_ink_px=float(chars_per_100_ink_px),
                token_indices=list(idxs),
            )
        )
    return features


def _sigmoid(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    exp_z = math.exp(z)
    return exp_z / (1.0 + exp_z)


def compute_calibration_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute ECE, Brier score, AUROC, and reliability bins for confidence calibration."""
    y = np.asarray(y_true, dtype=np.int64)
    p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y)
    if n == 0:
        return {"n": 0, "error_rate": 0.0, "ece": 0.0, "brier": 0.0, "auroc": 0.5, "bins": []}

    brier = float(np.mean((p - y) ** 2))
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_report: list[dict[str, float | int]] = []

    for i in range(n_bins):
        lo, hi = float(bin_edges[i]), float(bin_edges[i + 1])
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            continue
        avg_conf = float(np.mean(p[mask]))
        avg_acc = float(np.mean(y[mask]))
        ece += (cnt / n) * abs(avg_conf - avg_acc)
        bins_report.append(
            {
                "bin_low": round(lo, 2),
                "bin_high": round(hi, 2),
                "count": cnt,
                "mean_pred": round(avg_conf, 4),
                "empirical_freq": round(avg_acc, 4),
            }
        )

    if len(np.unique(y)) > 1:
        from sklearn.metrics import average_precision_score, roc_auc_score

        auroc = float(roc_auc_score(y, p))
        auprc = float(average_precision_score(y, p))
    else:
        auroc = 0.5
        auprc = float(np.mean(y))

    return {
        "n": int(n),
        "error_rate": round(float(np.mean(y)), 4),
        "ece": round(float(ece), 4),
        "brier": round(float(brier), 4),
        "auroc": round(float(auroc), 4),
        "auprc": round(float(auprc), 4),
        "bins": bins_report,
    }


@dataclass
class ConfidenceCalibrator:
    """Portable logistic calibrator predicting P(word_error | OCR features)."""

    feature_names: list[str]
    scaler_mean: list[float]
    scaler_scale: list[float]
    weights: list[float]
    bias: float
    error_threshold: float = 0.30

    def predict_error_prob(self, features: WordConfidenceFeatures) -> float:
        """Predict calibrated probability [0, 1] that a recognized word contains an OCR error."""
        vec = features.to_feature_vector()
        z = self.bias
        for x, mu, sd, w in zip(vec, self.scaler_mean, self.scaler_scale, self.weights):
            norm_x = (x - mu) / (sd if abs(sd) > 1e-8 else 1.0)
            z += norm_x * w
        return round(_sigmoid(z), 6)

    def predict_from_word_confidence(self, wc: WordConfidence) -> float:
        """Estimate calibrated error probability even if only WordConfidence is stored."""
        ent, marg = _fallback_step_entropy_and_margin(wc.raw_prob)
        synthetic = WordConfidenceFeatures(
            word=wc.word,
            min_prob=wc.raw_prob,
            mean_prob=wc.raw_prob,
            max_entropy=ent,
            mean_entropy=ent,
            min_margin=marg,
            num_subwords=max(1, len(wc.token_indices)),
            word_len=len(wc.word),
            has_non_alpha=1.0 if re.search(r"[^A-Za-z]", wc.word) else 0.0,
            chars_per_100_ink_px=4.0,
            token_indices=wc.token_indices,
        )
        return self.predict_error_prob(synthetic)

    def apply_to_line(
        self,
        line: RecognizedLine,
        word_features: Sequence[WordConfidenceFeatures] | None = None,
        omission_suspected: bool = False,
    ) -> RecognizedLine:
        """Populate WordConfidence.calibrated_error_prob and update uncertainty flags."""
        feat_by_idx: dict[tuple[int, ...], WordConfidenceFeatures] = {}
        if word_features:
            for wf in word_features:
                feat_by_idx[tuple(wf.token_indices)] = wf

        updated_wcs: list[WordConfidence] = []
        any_uncertain = omission_suspected
        for wc in line.word_confidences:
            wf = feat_by_idx.get(tuple(wc.token_indices))
            err_prob = (
                self.predict_error_prob(wf)
                if wf is not None
                else self.predict_from_word_confidence(wc)
            )
            uncertain = err_prob >= self.error_threshold or wc.raw_prob < (1.0 - self.error_threshold)
            if uncertain:
                any_uncertain = True
            updated_wcs.append(
                wc.model_copy(
                    update={
                        "calibrated_error_prob": round(err_prob, 4),
                        "is_uncertain": uncertain,
                    }
                )
            )

        return line.model_copy(
            update={
                "word_confidences": updated_wcs,
                "omission_suspected": omission_suspected,
                "needs_ocr_review": any_uncertain,
            }
        )

    @classmethod
    def fit(
        cls,
        X: Sequence[Sequence[float]],
        y_err: Sequence[int],
        error_threshold: float = 0.30,
        c_reg: float = 1.0,
    ) -> "ConfidenceCalibrator":
        """Fit standardized L2 logistic regression predicting P(word_error)."""
        from sklearn.linear_model import LogisticRegression
        from sklearn.preprocessing import StandardScaler

        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y_err, dtype=np.int64)
        if X_arr.shape[0] < 4 or len(np.unique(y_arr)) < 2:
            # Safe prior-aware fallback if training slice is degenerate
            base_err = float(np.mean(y_arr)) if len(y_arr) > 0 else 0.15
            base_err = min(0.95, max(0.05, base_err))
            bias = math.log(base_err / (1.0 - base_err))
            return cls(
                feature_names=list(FEATURE_NAMES),
                scaler_mean=[0.0] * len(FEATURE_NAMES),
                scaler_scale=[1.0] * len(FEATURE_NAMES),
                weights=[1.0, 0.5, 0.3, 0.3, 0.1, 0.1, 0.1],
                bias=round(bias, 6),
                error_threshold=error_threshold,
            )

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X_arr)
        try:
            clf = LogisticRegression(alpha=1.0 / max(1e-6, c_reg), max_iter=1000, random_state=42)
        except TypeError:
            clf = LogisticRegression(C=c_reg, max_iter=1000, random_state=42)
        clf.fit(X_scaled, y_arr)

        return cls(
            feature_names=list(FEATURE_NAMES),
            scaler_mean=[round(float(v), 6) for v in scaler.mean_.tolist()],
            scaler_scale=[round(float(v), 6) for v in scaler.scale_.tolist()],
            weights=[round(float(v), 6) for v in clf.coef_[0].tolist()],
            bias=round(float(clf.intercept_[0]), 6),
            error_threshold=error_threshold,
        )

    def save(self, path: Path | str) -> Path:
        """Persist calibrator weights cleanly as portable JSON."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        return out

    @classmethod
    def load(cls, path: Path | str) -> "ConfidenceCalibrator":
        """Load JSON calibrator artifact."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)


def _find_whitespace_gap_split_x(crop_gray: np.ndarray) -> int | None:
    """Locate a strong interior inter-word whitespace valley for split fallback."""
    h, w = crop_gray.shape[:2]
    if h < 14 or w < max(120, h * 3):
        return None
    bg = float(np.percentile(crop_gray, 90))
    ink = crop_gray < min(195.0, max(90.0, bg - 28.0))
    col_sums = np.sum(ink, axis=0)
    empty_cols = col_sums <= max(1, int(0.03 * h))

    # Search middle 20%..80% for widest quiet whitespace gap
    x_start = int(0.20 * w)
    x_end = int(0.80 * w)
    best_len = 0
    best_mid: int | None = None
    run_start: int | None = None

    for x in range(x_start, x_end):
        if empty_cols[x]:
            if run_start is None:
                run_start = x
        else:
            if run_start is not None:
                run_len = x - run_start
                if run_len > best_len:
                    best_len = run_len
                    best_mid = (run_start + x) // 2
                run_start = None
    if run_start is not None:
        run_len = x_end - run_start
        if run_len > best_len:
            best_len = run_len
            best_mid = (run_start + x_end) // 2

    min_gap_px = max(10, int(0.25 * h))
    if best_mid is None or best_len < min_gap_px:
        return None
    # Verify both sides actually carry substantial ink
    if np.sum(ink[:, :best_mid]) < h * 3 or np.sum(ink[:, best_mid:]) < h * 3:
        return None
    return best_mid


def _normalized_token_set(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def rerecognize_line_with_fallback(
    line: RecognizedLine,
    recognizer: TrOCRRecognizer,
    crop_image: Image.Image | np.ndarray | None = None,
    calibrator: ConfidenceCalibrator | None = None,
    raw_threshold: float = 0.70,
    calibrated_error_threshold: float = 0.30,
    rerecognition_num_beams: int = 6,
    max_attempts: int = 2,
) -> RecognizedLine:
    """Re-run TrOCR on uncertain lines using preprocessing variants, higher beams, and splits."""
    ink_stats: LineInkStats | None = None
    img_source = crop_image if crop_image is not None else line.crop_path
    if img_source is not None:
        ink_stats = compute_line_ink_stats(img_source, line.text)

    has_low_conf_word = any(w.is_uncertain or w.raw_prob < raw_threshold for w in line.word_confidences)
    has_high_cal_err = any(
        w.calibrated_error_prob is not None and w.calibrated_error_prob >= calibrated_error_threshold
        for w in line.word_confidences
    )
    omission = ink_stats.omission_suspected if ink_stats is not None else False

    if not (line.needs_ocr_review or has_low_conf_word or has_high_cal_err or omission):
        return line

    if img_source is None:
        return line.model_copy(update={"reprocessed": True, "needs_ocr_review": True})

    if isinstance(img_source, (str, Path)):
        with Image.open(img_source) as im:
            raw_gray = to_grayscale(np.asarray(im.convert("L"), dtype=np.uint8))
    elif isinstance(img_source, Image.Image):
        raw_gray = to_grayscale(np.asarray(img_source.convert("L"), dtype=np.uint8))
    else:
        raw_gray = to_grayscale(img_source)

    variants = build_ablation_variants(raw_gray)
    soft_clahe = apply_clahe(raw_gray, clip_limit=3.0, tile_grid_size=(8, 8))
    candidate_imgs: list[tuple[str, np.ndarray]] = [
        ("clahe_high_beam", variants["clahe"]),
        ("raw_gray_high_beam", variants["raw_gray"]),
        ("strong_clahe_high_beam", soft_clahe),
    ][: max(1, max_attempts)]

    orig_beams = recognizer.config.num_beams
    orig_pad = recognizer.config.aspect_pad_max_ratio
    candidates: list[tuple[str, str, float, list[WordConfidence]]] = [
        ("original", line.text, line.line_confidence, list(line.word_confidences))
    ]

    try:
        recognizer.config.num_beams = max(orig_beams, rerecognition_num_beams)
        recognizer.config.aspect_pad_max_ratio = orig_pad or 10.0

        preds = recognizer.recognize_batch([img for _, img in candidate_imgs])
        for (v_name, _), pred in zip(candidate_imgs, preds):
            candidates.append((v_name, pred.text, pred.line_confidence, pred.word_confidences))

        # Word-gap split fallback if omission suspected or confidence stays low
        best_so_far_conf = max(c[2] for c in candidates)
        if omission or best_so_far_conf < raw_threshold:
            split_x = _find_whitespace_gap_split_x(raw_gray)
            if split_x is not None:
                left_crop = variants["clahe"][:, :split_x]
                right_crop = variants["clahe"][:, split_x:]
                split_preds = recognizer.recognize_batch([left_crop, right_crop])
                merged_text = " ".join(p.text.strip() for p in split_preds if p.text.strip()).strip()
                merged_wcs = list(split_preds[0].word_confidences) + list(split_preds[1].word_confidences)
                merged_conf = min(split_preds[0].line_confidence, split_preds[1].line_confidence)
                if merged_text:
                    candidates.append(("whitespace_split", merged_text, merged_conf, merged_wcs))
    finally:
        recognizer.config.num_beams = orig_beams
        recognizer.config.aspect_pad_max_ratio = orig_pad

    # Score candidates combining line confidence and cross-variant token consensus
    non_empty = [c for c in candidates if c[1].strip()]
    if not non_empty:
        return line.model_copy(update={"reprocessed": True, "needs_ocr_review": True})

    def _candidate_score(cand: tuple[str, str, float, list[WordConfidence]]) -> float:
        name, txt, l_conf, _wcs = cand
        toks_c = _normalized_token_set(txt)
        agreements = 0.0
        for other_name, other_txt, _, _ in non_empty:
            if other_name == name:
                continue
            toks_o = _normalized_token_set(other_txt)
            if toks_c and toks_o:
                agreements += len(toks_c & toks_o) / len(toks_c | toks_o)
        consensus_bonus = (agreements / max(1, len(non_empty) - 1)) * 0.15
        # Penalize abnormally short hypotheses when ink suggests omission
        len_penalty = -0.25 if (omission and len(re.sub(r"\s+", "", txt)) <= 2) else 0.0
        return l_conf + consensus_bonus + len_penalty

    best_name, best_text, best_conf, best_wcs = max(non_empty, key=_candidate_score)

    updated = line.model_copy(
        update={
            "text": best_text,
            "line_confidence": round(best_conf, 6),
            "word_confidences": best_wcs,
            "reprocessed": True,
        }
    )

    post_omission = (
        compute_line_ink_stats(img_source, best_text).omission_suspected
        if img_source is not None
        else omission
    )
    if calibrator is not None:
        updated = calibrator.apply_to_line(updated, omission_suspected=post_omission)
        still_uncertain = updated.needs_ocr_review
    else:
        still_uncertain = any(w.raw_prob < raw_threshold for w in updated.word_confidences)

    # Clear OCR review flag only if re-recognition yielded a clean confident improvement
    if (
        best_name != "original"
        and not still_uncertain
        and not post_omission
        and best_conf >= max(line.line_confidence + 0.03, raw_threshold)
    ):
        updated = updated.model_copy(
            update={"omission_suspected": False, "needs_ocr_review": False}
        )
    else:
        # Preserve review flag if uncertainty or omission remains unresolved
        updated = updated.model_copy(
            update={
                "omission_suspected": post_omission,
                "needs_ocr_review": bool(still_uncertain or post_omission),
            }
        )

    return updated


def rerecognize_answer_lines(
    answer: RecognizedAnswer,
    recognizer: TrOCRRecognizer,
    calibrator: ConfidenceCalibrator | None = None,
    raw_threshold: float = 0.70,
    calibrated_error_threshold: float = 0.30,
    rerecognition_num_beams: int = 6,
    max_attempts: int = 2,
) -> RecognizedAnswer:
    """Re-recognize uncertain lines inside a RecognizedAnswer and rebuild text/spans."""
    if not answer.lines:
        return answer

    updated_lines: list[RecognizedLine] = []
    for ln in answer.lines:
        updated_lines.append(
            rerecognize_line_with_fallback(
                line=ln,
                recognizer=recognizer,
                calibrator=calibrator,
                raw_threshold=raw_threshold,
                calibrated_error_threshold=calibrated_error_threshold,
                rerecognition_num_beams=rerecognition_num_beams,
                max_attempts=max_attempts,
            )
        )

    text_parts: list[str] = []
    char_spans: list[CharSpanMapping] = []
    uncertain_words: list[str] = []
    cursor = 0
    needs_review = False

    for idx, ln in enumerate(updated_lines):
        if idx > 0:
            text_parts.append("\n")
            cursor += 1
        start_c = cursor
        text_parts.append(ln.text)
        cursor += len(ln.text)
        char_spans.append(
            CharSpanMapping(
                start_char=start_c,
                end_char=cursor,
                line_id=ln.line_id,
                page_number=ln.page_number,
                bbox=ln.bbox,
            )
        )
        if ln.needs_ocr_review:
            needs_review = True
        for wc in ln.word_confidences:
            if wc.is_uncertain:
                uncertain_words.append(wc.word)
                needs_review = True

    return answer.model_copy(
        update={
            "lines": updated_lines,
            "full_text": "".join(text_parts),
            "char_spans": char_spans,
            "uncertain_words": uncertain_words,
            "review_status": ReviewStatus.NEEDS_REVIEW if needs_review else ReviewStatus.PENDING,
        }
    )
