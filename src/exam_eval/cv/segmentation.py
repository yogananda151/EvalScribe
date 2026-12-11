"""Phase 2 (P2.5): Handwritten text-line segmentation using projection profiles & CCA."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from exam_eval.schemas import BoundingBox
from .layout import PageLayout


@dataclass
class SegmentationConfig:
    """Parameters for handwritten line extraction and crop padding."""

    line_padding_px: int = 10
    min_line_height_px: int = 18
    min_line_width_px: int = 40
    min_ink_pixels: int = 150
    min_real_ink_pixels: int = 60
    real_ink_gray_threshold: int = 165
    row_density_fraction: float = 0.06
    merge_split_ratio: float = 1.85
    min_margin_crop_ink: int = 45


@dataclass
class LineSegment:
    """Extracted single handwritten line crop linked to exact page coordinates."""

    line_id: str
    sheet_id: str
    page_number: int
    line_index: int
    bbox: BoundingBox
    crop_path: str
    margin_bbox: BoundingBox | None = None
    margin_crop_path: str | None = None


def _smooth_1d(arr: np.ndarray, kernel_size: int = 7) -> np.ndarray:
    if arr.size < kernel_size:
        return arr.astype(np.float64)
    kernel = np.ones(kernel_size, dtype=np.float64) / float(kernel_size)
    return np.convolve(arr.astype(np.float64), kernel, mode="same")


def _find_active_bands(row_proj: np.ndarray, threshold: float, min_gap: int = 4) -> list[tuple[int, int]]:
    """Group contiguous active rows into (y1, y2) intervals, bridging tiny gaps."""
    active = row_proj > threshold
    bands: list[tuple[int, int]] = []
    in_band = False
    start = 0
    for y, flag in enumerate(active):
        if flag and not in_band:
            start = y
            in_band = True
        elif not flag and in_band:
            bands.append((start, y))
            in_band = False
    if in_band:
        bands.append((start, len(active)))

    if not bands:
        return []

    merged: list[tuple[int, int]] = [bands[0]]
    for y1, y2 in bands[1:]:
        prev_y1, prev_y2 = merged[-1]
        if y1 - prev_y2 <= min_gap:
            merged[-1] = (prev_y1, y2)
        else:
            merged.append((y1, y2))
    return merged


def _split_tall_band(
    raw_row_proj: np.ndarray,
    y1: int,
    y2: int,
    median_h: float,
    split_ratio: float,
    min_height: int,
) -> list[tuple[int, int]]:
    """Recursively split tall merged bands at the deepest horizontal valley."""
    height = y2 - y1
    if median_h <= 0 or height <= split_ratio * median_h or height < 2 * min_height:
        return [(y1, y2)]

    inner_start = y1 + int(0.28 * height)
    inner_end = y1 + int(0.72 * height)
    if inner_end <= inner_start + 2:
        return [(y1, y2)]

    sub_proj = _smooth_1d(raw_row_proj[inner_start:inner_end], kernel_size=5)
    valley_rel = int(np.argmin(sub_proj))
    split_y = inner_start + valley_rel
    if split_y - y1 < min_height or y2 - split_y < min_height:
        return [(y1, y2)]

    return _split_tall_band(raw_row_proj, y1, split_y, median_h, split_ratio, min_height) + _split_tall_band(
        raw_row_proj, split_y, y2, median_h, split_ratio, min_height
    )


def segment_page_lines(
    ocr_gray: np.ndarray,
    layout: PageLayout,
    sheet_id: str,
    page_number: int,
    output_dir: Path | str,
    config: SegmentationConfig | None = None,
    raw_gray: np.ndarray | None = None,
) -> list[LineSegment]:
    """Segment a preprocessed, layout-analyzed page into ordered single-line crops."""
    if layout.is_blank:
        return []

    cfg = config or SegmentationConfig()
    h, w = ocr_gray.shape[:2]
    bx1, by1, bx2, by2 = layout.body_bbox
    body_mask = layout.clean_mask[by1:by2, bx1:bx2]
    if body_mask.size == 0:
        return []

    # Mild horizontal dilation bridges intra-line word gaps without merging vertical lines
    horiz_k = cv2.getStructuringElement(cv2.MORPH_RECT, (max(11, int(w * 0.012)), 1))
    bridged = cv2.dilate(body_mask, horiz_k)

    raw_row_proj = np.sum(body_mask > 0, axis=1).astype(np.float64)
    bridged_row_proj = _smooth_1d(np.sum(bridged > 0, axis=1), kernel_size=5)

    non_zero_rows = bridged_row_proj[bridged_row_proj > 0]
    if non_zero_rows.size == 0:
        return []

    peak_ref = float(np.percentile(non_zero_rows, 90))
    thresh = max(12.0, peak_ref * cfg.row_density_fraction)
    initial_bands = _find_active_bands(bridged_row_proj, threshold=thresh, min_gap=3)

    valid_heights = [y2 - y1 for y1, y2 in initial_bands if (y2 - y1) >= cfg.min_line_height_px]
    if not valid_heights:
        return []
    median_h = float(np.median(valid_heights))

    split_bands: list[tuple[int, int]] = []
    for y1, y2 in initial_bands:
        if (y2 - y1) < cfg.min_line_height_px:
            continue
        split_bands.extend(
            _split_tall_band(
                raw_row_proj,
                y1,
                y2,
                median_h=median_h,
                split_ratio=cfg.merge_split_ratio,
                min_height=cfg.min_line_height_px,
            )
        )

    out_root = Path(output_dir) / sheet_id / f"page_{page_number:03d}"
    out_root.mkdir(parents=True, exist_ok=True)

    segments: list[LineSegment] = []
    line_counter = 0

    for rel_y1, rel_y2 in split_bands:
        band_mask = body_mask[rel_y1:rel_y2, :]
        ink_pixels = int(np.sum(band_mask > 0))
        if ink_pixels < cfg.min_ink_pixels:
            continue

        col_proj = np.sum(band_mask > 0, axis=0)
        xs = np.where(col_proj > 0)[0]
        if xs.size == 0:
            continue

        rel_x1, rel_x2 = int(xs[0]), int(xs[-1]) + 1
        if (rel_x2 - rel_x1) < cfg.min_line_width_px:
            continue

        # Verify line actually contains real dark pen ink (rejects faint bleed-through ghosts)
        if raw_gray is not None:
            raw_crop = raw_gray[by1 + rel_y1 : by1 + rel_y2, bx1 + rel_x1 : bx1 + rel_x2]
            if int(np.sum(raw_crop < cfg.real_ink_gray_threshold)) < cfg.min_real_ink_pixels:
                continue

        # Convert back to full-page coordinates with safe padding
        pad = cfg.line_padding_px
        min_body_x = (layout.left_margin_x + 2) if layout.left_margin_x is not None else 0
        px1 = max(min_body_x, bx1 + rel_x1 - pad)
        py1 = max(0, by1 + rel_y1 - pad)
        px2 = min(w, bx1 + rel_x2 + pad)
        py2 = min(h, by1 + rel_y2 + pad)
        if (py2 - py1) < cfg.min_line_height_px or (px2 - px1) < cfg.min_line_width_px:
            continue

        line_counter += 1
        line_id = f"{sheet_id}_p{page_number:03d}_l{line_counter:03d}"
        crop_path = out_root / f"{line_id}.png"
        crop_img = ocr_gray[py1:py2, px1:px2]
        cv2.imwrite(str(crop_path), crop_img)

        # Optional left-margin crop (captures Q. No. when written left of margin divider)
        margin_bbox = None
        margin_crop_path = None
        if layout.left_margin_x is not None and layout.left_margin_x > 25:
            mx2 = max(1, layout.left_margin_x - 3)
            margin_band = layout.clean_mask[py1:py2, 0:mx2]
            if int(np.sum(margin_band > 0)) >= cfg.min_margin_crop_ink:
                m_xs = np.where(np.sum(margin_band > 0, axis=0) > 0)[0]
                if m_xs.size > 0:
                    mx1 = max(0, int(m_xs[0]) - 6)
                    mx2_tight = min(mx2, int(m_xs[-1]) + 6)
                    if mx2_tight > mx1 + 4:
                        margin_bbox = BoundingBox(x1=mx1, y1=py1, x2=mx2_tight, y2=py2)
                        m_path = out_root / f"{line_id}_margin.png"
                        cv2.imwrite(str(m_path), ocr_gray[py1:py2, mx1:mx2_tight])
                        margin_crop_path = str(m_path).replace("\\", "/")

        segments.append(
            LineSegment(
                line_id=line_id,
                sheet_id=sheet_id,
                page_number=page_number,
                line_index=line_counter,
                bbox=BoundingBox(x1=px1, y1=py1, x2=px2, y2=py2),
                crop_path=str(crop_path).replace("\\", "/"),
                margin_bbox=margin_bbox,
                margin_crop_path=margin_crop_path,
            )
        )

    return segments
