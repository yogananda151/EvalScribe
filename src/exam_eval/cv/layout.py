"""Phase 2 (P2.3): Page layout analysis, blank/bleed-through detection, and margin masking."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class LayoutConfig:
    """Parameters governing blank-page filtering, margin detection, and line cleanup."""

    blank_dark_pixel_threshold: int = 165
    blank_min_dark_ratio: float = 0.0012
    left_margin_ratio_range: tuple[float, float] = (0.03, 0.22)
    min_vertical_line_ratio: float = 0.30
    min_horizontal_line_ratio: float = 0.45


@dataclass
class PageLayout:
    """Detected structural metadata and cleaned segmentation mask for one page."""

    is_blank: bool
    dark_ink_ratio: float
    left_margin_x: int | None
    header_y: int | None
    body_bbox: tuple[int, int, int, int]
    clean_mask: np.ndarray


def detect_blank_or_bleedthrough(
    raw_gray: np.ndarray,
    dark_threshold: int = 165,
    min_dark_ratio: float = 0.0012,
) -> tuple[bool, float]:
    """Detect blank or faint back-side bleed-through pages using raw grayscale ink density.

    Must run BEFORE CLAHE so faint back-side ink bleed-through is not stretched into false signal.
    """
    if raw_gray.size == 0:
        return True, 0.0
    dark_ratio = float(np.mean(raw_gray < dark_threshold))
    return dark_ratio < min_dark_ratio, dark_ratio


def _extract_vertical_margin_candidates(mask: np.ndarray) -> np.ndarray:
    """Extract tall vertical lines while tolerating slight hand-drawn horizontal wobble."""
    h = mask.shape[0]
    # Bridge small horizontal hand-drawn wobble (height=1 never merges vertical line gaps)
    horiz_wobble = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 1))
    bridged = cv2.dilate(mask, horiz_wobble)
    v_kernel_len = max(40, int(h * 0.12))
    v_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, v_kernel_len))
    return cv2.morphologyEx(bridged, cv2.MORPH_OPEN, v_kernel)


def detect_left_margin_x(
    mask: np.ndarray,
    ratio_range: tuple[float, float] = (0.03, 0.22),
    min_vertical_ratio: float = 0.30,
) -> int | None:
    """Find a vertical margin divider line within the expected left-band ratio."""
    h, w = mask.shape[:2]
    x_min = int(w * ratio_range[0])
    x_max = int(w * ratio_range[1])
    if x_max <= x_min:
        return None

    vertical = _extract_vertical_margin_candidates(mask)
    band = vertical[:, x_min:x_max]
    col_coverage = np.sum(band > 0, axis=0) / float(h)
    best_rel_x = int(np.argmax(col_coverage))
    if col_coverage[best_rel_x] >= min_vertical_ratio:
        return x_min + best_rel_x
    return None


def detect_header_line_y(
    mask: np.ndarray,
    max_header_ratio: float = 0.20,
    min_horizontal_ratio: float = 0.45,
) -> int | None:
    """Find a horizontal divider line near the top of the page (e.g., exam sheet header)."""
    h, w = mask.shape[:2]
    y_max = int(h * max_header_ratio)
    if y_max <= 10:
        return None

    h_kernel_len = max(35, int(w * 0.08))
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (h_kernel_len, 1))
    horizontal = cv2.morphologyEx(mask, cv2.MORPH_OPEN, h_kernel)

    band = horizontal[:y_max, :]
    row_coverage = np.sum(band > 0, axis=1) / float(w)
    best_y = int(np.argmax(row_coverage))
    if row_coverage[best_y] >= min_horizontal_ratio:
        return best_y
    return None


def remove_long_structural_lines(
    mask: np.ndarray,
    min_horizontal_ratio: float = 0.45,
    min_vertical_ratio: float = 0.30,
) -> np.ndarray:
    """Suppress page-wide ruled/margin lines from the segmentation mask without hurting words."""
    h, w = mask.shape[:2]
    cleaned = mask.copy()

    # Horizontal structural lines (tolerate slight vertical wobble with 1x5 bridge)
    h_bridged = cv2.dilate(cleaned, cv2.getStructuringElement(cv2.MORPH_RECT, (1, 5)))
    h_len = max(40, int(w * min_horizontal_ratio))
    long_h = cv2.morphologyEx(
        h_bridged, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (h_len, 1))
    )
    long_h = cv2.dilate(long_h, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 7)))

    # Vertical structural margin lines (using wobble-tolerant extractor)
    long_v = _extract_vertical_margin_candidates(cleaned)
    long_v = cv2.dilate(long_v, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 3)))

    cleaned[long_h > 0] = 0
    cleaned[long_v > 0] = 0
    return cleaned


def analyze_page_layout(
    raw_gray: np.ndarray,
    seg_mask: np.ndarray,
    config: LayoutConfig | None = None,
) -> PageLayout:
    """Analyze page margins, header dividers, structural lines, and blank/bleed-through status."""
    cfg = config or LayoutConfig()
    h, w = seg_mask.shape[:2]

    is_blank, dark_ratio = detect_blank_or_bleedthrough(
        raw_gray,
        dark_threshold=cfg.blank_dark_pixel_threshold,
        min_dark_ratio=cfg.blank_min_dark_ratio,
    )
    if is_blank:
        return PageLayout(
            is_blank=True,
            dark_ink_ratio=dark_ratio,
            left_margin_x=None,
            header_y=None,
            body_bbox=(0, 0, w, h),
            clean_mask=np.zeros_like(seg_mask),
        )

    left_margin_x = detect_left_margin_x(
        seg_mask,
        ratio_range=cfg.left_margin_ratio_range,
        min_vertical_ratio=cfg.min_vertical_line_ratio,
    )
    header_y = detect_header_line_y(
        seg_mask,
        min_horizontal_ratio=cfg.min_horizontal_line_ratio,
    )

    clean_mask = remove_long_structural_lines(
        seg_mask,
        min_horizontal_ratio=cfg.min_horizontal_line_ratio,
        min_vertical_ratio=cfg.min_vertical_line_ratio,
    )

    body_x1 = (left_margin_x + 4) if left_margin_x is not None else 0
    body_y1 = (header_y + 4) if header_y is not None else 0
    return PageLayout(
        is_blank=False,
        dark_ink_ratio=dark_ratio,
        left_margin_x=left_margin_x,
        header_y=header_y,
        body_bbox=(body_x1, body_y1, w, h),
        clean_mask=clean_mask,
    )
