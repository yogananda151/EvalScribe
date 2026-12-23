"""Shared OCR diagnostic, layout Ink-F1, and statistical significance utilities.

Implements lightweight, dependency-minimal (NumPy + SciPy + stdlib) diagnostics:
  - Output-failure auditing (empty, caption/refusal, repetition loop, very short)
    adapted from Alsubhi et al. (arXiv:2610.25235v1, Table 13).
  - Automatic Ink F1 for bounding-box evaluation without ground-truth text.
  - 95% percentile bootstrap confidence intervals, paired bootstrap difference CIs,
    Wilcoxon signed-rank test, and McNemar exact/continuity-corrected test.
"""

from __future__ import annotations

import math
import re
import unicodedata
from typing import Any, Sequence

import numpy as np
from scipy import ndimage, stats

CAPTION_OR_REFUSAL_PATTERNS: tuple[str, ...] = (
    "this image shows",
    "appears to be",
    "i'm sorry",
    "i am sorry",
    "as an ai",
)


def normalize_ocr_text_basic(text: str) -> str:
    """Apply Unicode NFC normalization and collapse runs of whitespace."""
    norm = unicodedata.normalize("NFC", text or "")
    return re.sub(r"\s+", " ", norm).strip()


def detect_ocr_output_failures(
    text: str,
    *,
    min_chars: int = 3,
    repetition_ngram: int = 6,
    repetition_min_words: int = 12,
    repetition_ratio_threshold: float = 0.5,
) -> list[str]:
    """Detect common OCR/VLM output failures after NFC + whitespace normalization.

    Categories may overlap:
      - ``empty``: no text returned.
      - ``caption_or_refusal``: model described the image or refused transcription.
      - ``repetition_loop``: >50% of 6-word sequences repeated (when >=12 words).
      - ``very_short``: non-empty output shorter than ``min_chars``.
    """
    norm = normalize_ocr_text_basic(text)
    if not norm:
        return ["empty"]

    flags: list[str] = []
    lower = norm.lower()

    if any(pat in lower for pat in CAPTION_OR_REFUSAL_PATTERNS):
        flags.append("caption_or_refusal")

    words = lower.split()
    if len(words) >= repetition_min_words and len(words) >= repetition_ngram:
        ngrams = [
            tuple(words[i : i + repetition_ngram])
            for i in range(len(words) - repetition_ngram + 1)
        ]
        repeated_count = len(ngrams) - len(set(ngrams))
        if ngrams and (repeated_count / len(ngrams)) > repetition_ratio_threshold:
            flags.append("repetition_loop")

    if len(norm) < min_chars:
        flags.append("very_short")

    return flags


def _extract_box_xyxy(box: Any) -> tuple[int, int, int, int]:
    """Extract integer (x1, y1, x2, y2) from a tuple/list, BBox-like object, or LineSegment."""
    if hasattr(box, "bbox"):
        box = box.bbox
    if hasattr(box, "x1") and hasattr(box, "y1") and hasattr(box, "x2") and hasattr(box, "y2"):
        return int(round(box.x1)), int(round(box.y1)), int(round(box.x2)), int(round(box.y2))
    x1, y1, x2, y2 = box
    return int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2))


def compute_ink_box_f1(
    gray_or_mask: np.ndarray,
    boxes: Sequence[Any],
    *,
    ink_threshold: int = 200,
    foreground_is_dark: bool = True,
    ink_dilate_px: int = 0,
) -> dict[str, float]:
    """Compute automatic Ink F1 (harmonic mean of ink recall and box precision).

    Args:
        gray_or_mask: 2D boolean mask (True = ink) or 2D/3D uint8 grayscale/RGB page image.
        boxes: Sequence of ``(x1, y1, x2, y2)`` tuples, BBox objects, or LineSegment objects.
        ink_threshold: Intensity cutoff used when ``gray_or_mask`` is non-boolean.
        foreground_is_dark: If True, pixels ``< ink_threshold`` are treated as ink.
        ink_dilate_px: Optional binary dilation radius (in pixels) on the ink mask.
    """
    arr = np.asarray(gray_or_mask)
    if arr.ndim == 3:
        # Simple luminance projection without requiring cv2
        arr = arr.mean(axis=2)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D mask or 2D/3D image, got shape {arr.shape}")

    h, w = arr.shape
    if arr.dtype == np.bool_:
        ink_mask = arr.copy()
    else:
        uniq = np.unique(arr)
        if uniq.size <= 2 and set(uniq.tolist()).issubset({0, 1}):
            ink_mask = arr.astype(bool)
        elif foreground_is_dark:
            ink_mask = arr < ink_threshold
        else:
            ink_mask = arr >= ink_threshold

    if ink_dilate_px > 0 and ink_mask.any():
        k = 2 * int(ink_dilate_px) + 1
        ink_mask = ndimage.binary_dilation(ink_mask, structure=np.ones((k, k), dtype=bool))

    box_mask = np.zeros((h, w), dtype=bool)
    for raw_box in boxes:
        x1, y1, x2, y2 = _extract_box_xyxy(raw_box)
        x1c = max(0, min(w, x1))
        x2c = max(0, min(w, x2))
        y1c = max(0, min(h, y1))
        y2c = max(0, min(h, y2))
        if x2c > x1c and y2c > y1c:
            box_mask[y1c:y2c, x1c:x2c] = True

    ink_pixels = int(ink_mask.sum())
    box_pixels = int(box_mask.sum())
    overlap = int((ink_mask & box_mask).sum())

    if ink_pixels == 0:
        ink_recall = 1.0 if box_pixels == 0 else 0.0
    else:
        ink_recall = overlap / ink_pixels

    box_precision = (overlap / box_pixels) if box_pixels > 0 else 0.0
    if ink_recall + box_precision > 0.0:
        ink_f1 = 2.0 * ink_recall * box_precision / (ink_recall + box_precision)
    else:
        ink_f1 = 0.0

    return {
        "ink_recall": round(float(ink_recall), 4),
        "box_precision": round(float(box_precision), 4),
        "ink_f1": round(float(ink_f1), 4),
        "num_boxes": len(boxes),
    }


def bootstrap_ci_95(
    values: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    ci: float = 0.95,
) -> dict[str, float]:
    """Compute percentile bootstrap mean and confidence interval."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n": 0}
    mean_val = float(np.mean(arr))
    if arr.size == 1 or n_resamples <= 0:
        return {
            "mean": round(mean_val, 4),
            "ci_low": round(mean_val, 4),
            "ci_high": round(mean_val, 4),
            "n": int(arr.size),
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_resamples, arr.size))
    boot_means = arr[idx].mean(axis=1)
    alpha = 0.5 * (1.0 - ci)
    low, high = np.quantile(boot_means, [alpha, 1.0 - alpha])
    return {
        "mean": round(mean_val, 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        "n": int(arr.size),
    }


def paired_bootstrap_diff_ci(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    *,
    n_resamples: int = 2000,
    seed: int = 42,
    ci: float = 0.95,
) -> dict[str, Any]:
    """Compute paired percentile bootstrap CI for ``diff = B - A``.

    For error metrics (CER, WER, MAE), negative ``mean_diff`` means ``B`` improved over ``A``.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired arrays must match in length, got {a.shape} vs {b.shape}")
    if a.size == 0:
        return {
            "mean_diff_b_minus_a": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "p_value": 1.0,
            "significant": False,
            "n": 0,
        }

    diffs = b - a
    mean_diff = float(np.mean(diffs))
    if a.size == 1 or np.allclose(diffs, diffs[0]):
        p_val = 0.0 if abs(mean_diff) > 0.0 and a.size > 1 else 1.0
        sig = bool(p_val < (1.0 - ci))
        return {
            "mean_diff_b_minus_a": round(mean_diff, 4),
            "ci_low": round(mean_diff, 4),
            "ci_high": round(mean_diff, 4),
            "p_value": round(p_val, 4),
            "significant": sig,
            "n": int(a.size),
        }

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, diffs.size, size=(n_resamples, diffs.size))
    boot_means = diffs[idx].mean(axis=1)
    alpha = 0.5 * (1.0 - ci)
    low, high = np.quantile(boot_means, [alpha, 1.0 - alpha])
    p_two_sided = min(1.0, 2.0 * min(float(np.mean(boot_means <= 0.0)), float(np.mean(boot_means >= 0.0))))
    return {
        "mean_diff_b_minus_a": round(mean_diff, 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        "p_value": round(p_two_sided, 4),
        "significant": bool(low > 0.0 or high < 0.0),
        "n": int(a.size),
    }


def paired_wilcoxon_test(
    errors_a: Sequence[float],
    errors_b: Sequence[float],
) -> dict[str, Any]:
    """Run two-sided Wilcoxon signed-rank test on paired sample errors (B - A)."""
    a = np.asarray(errors_a, dtype=np.float64)
    b = np.asarray(errors_b, dtype=np.float64)
    if a.shape != b.shape:
        raise ValueError(f"Paired arrays must match in length, got {a.shape} vs {b.shape}")
    diffs = b - a
    nonzero = int(np.count_nonzero(~np.isclose(diffs, 0.0)))
    if nonzero == 0 or diffs.size < 2:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "n_nonzero": nonzero,
            "significant_0_05": False,
        }

    res = stats.wilcoxon(diffs, zero_method="wilcox")
    pval = float(res.pvalue) if math.isfinite(float(res.pvalue)) else 1.0
    return {
        "statistic": round(float(res.statistic), 4),
        "p_value": round(pval, 6),
        "n_nonzero": nonzero,
        "significant_0_05": bool(pval < 0.05),
    }


def mcnemar_test(
    correct_a: Sequence[bool],
    correct_b: Sequence[bool],
) -> dict[str, Any]:
    """Run paired McNemar test on exact-match correctness indicators for systems A and B."""
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    if a.shape != b.shape:
        raise ValueError(f"Paired arrays must match in length, got {a.shape} vs {b.shape}")

    b01 = int(np.sum((~a) & b))  # B right, A wrong
    b10 = int(np.sum(a & (~b)))  # A right, B wrong
    n_disc = b01 + b10

    if n_disc == 0:
        return {
            "b01_b_only": b01,
            "b10_a_only": b10,
            "p_value": 1.0,
            "method": "none",
            "significant_0_05": False,
        }

    if n_disc < 25:
        pval = float(stats.binomtest(b01, n_disc, 0.5).pvalue)
        method = "exact_binomial"
    else:
        chi2 = ((abs(b01 - b10) - 1.0) ** 2) / n_disc
        pval = float(1.0 - stats.chi2.cdf(chi2, df=1))
        method = "chi2_cc"

    return {
        "b01_b_only": b01,
        "b10_a_only": b10,
        "p_value": round(pval, 6),
        "method": method,
        "significant_0_05": bool(pval < 0.05),
    }
