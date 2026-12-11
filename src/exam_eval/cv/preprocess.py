"""Phase 2 (P2.2): Adaptive OpenCV preprocessing keeping TrOCR strokes intact.

Design principle:
- Hard thresholding/binarization is computed strictly on a separate `segmentation_mask`
  used by OpenCV layout and line-finding stages.
- `ocr_image` preserves grayscale/CLAHE anti-aliased stroke gradients needed by TrOCR.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class PreprocessConfig:
    """Configuration parameters for adaptive page preprocessing."""

    apply_denoise: bool = True
    apply_deskew: bool = True
    apply_clahe: bool = True
    clahe_clip_limit: float = 2.0
    clahe_tile_grid_size: tuple[int, int] = (8, 8)
    max_skew_degrees: float = 12.0


@dataclass
class PreprocessedPage:
    """Container separating TrOCR-safe grayscale image from OpenCV binary mask."""

    raw_gray: np.ndarray
    ocr_gray: np.ndarray
    segmentation_mask: np.ndarray
    skew_angle_deg: float


def load_image_bgr(image_path: Path | str) -> np.ndarray:
    """Load an image file in BGR format with clear error handling."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Image not found: {path}")
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"OpenCV failed to decode image: {path}")
    return img


def to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert BGR or RGB image to single-channel uint8 grayscale."""
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def denoise_grayscale(gray: np.ndarray) -> np.ndarray:
    """Apply gentle edge-preserving denoising for scanner speckle."""
    return cv2.fastNlMeansDenoising(gray, h=7, templateWindowSize=7, searchWindowSize=21)


def apply_clahe(
    gray: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Enhance local stroke contrast without discarding grayscale shading."""
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    return clahe.apply(gray)


def build_segmentation_mask(gray: np.ndarray) -> np.ndarray:
    """Create binary foreground mask (ink=255, background=0) strictly for OpenCV layout."""
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    return cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=31,
        C=18,
    )


def estimate_skew_angle(gray: np.ndarray, max_angle_deg: float = 12.0) -> float:
    """Estimate dominant page skew angle via horizontal projection variance sweep."""
    mask = build_segmentation_mask(gray)
    # Downscale for fast skew search while keeping line structure crisp
    scale = min(1.0, 900.0 / max(mask.shape[:2]))
    if scale < 1.0:
        small = cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        small = mask

    h, w = small.shape
    center = (w / 2.0, h / 2.0)

    def projection_score(angle: float) -> float:
        rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            small, rot_mat, (w, h), flags=cv2.INTER_NEAREST, borderValue=0
        )
        row_sums = np.sum(rotated > 0, axis=1, dtype=np.float64)
        return float(np.var(row_sums))

    # Coarse sweep followed by fine local search
    coarse_angles = np.linspace(-max_angle_deg, max_angle_deg, 25)
    best_angle = max(coarse_angles, key=projection_score)
    fine_angles = np.linspace(best_angle - 1.5, best_angle + 1.5, 13)
    best_angle = max(fine_angles, key=projection_score)

    if abs(best_angle) < 0.25:
        return 0.0
    return float(best_angle)


def rotate_grayscale(gray: np.ndarray, angle_deg: float) -> np.ndarray:
    """Rotate grayscale page around its center with white background padding."""
    if abs(angle_deg) < 1e-3:
        return gray
    h, w = gray.shape[:2]
    rot_mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle_deg, 1.0)
    return cv2.warpAffine(
        gray,
        rot_mat,
        (w, h),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )


def preprocess_page(
    image_path: Path | str,
    config: PreprocessConfig | None = None,
) -> PreprocessedPage:
    """Run configurable preprocessing returning TrOCR-safe grayscale and binary mask."""
    cfg = config or PreprocessConfig()
    bgr = load_image_bgr(image_path)
    gray = to_grayscale(bgr)

    if cfg.apply_denoise:
        gray = denoise_grayscale(gray)

    skew_angle = 0.0
    if cfg.apply_deskew:
        skew_angle = estimate_skew_angle(gray, max_angle_deg=cfg.max_skew_degrees)
        gray = rotate_grayscale(gray, skew_angle)

    ocr_gray = (
        apply_clahe(gray, clip_limit=cfg.clahe_clip_limit, tile_grid_size=cfg.clahe_tile_grid_size)
        if cfg.apply_clahe
        else gray
    )
    # Build segmentation mask from raw_gray (before CLAHE) so faint bleed-through isn't amplified
    seg_mask = build_segmentation_mask(gray)

    return PreprocessedPage(
        raw_gray=gray,
        ocr_gray=ocr_gray,
        segmentation_mask=seg_mask,
        skew_angle_deg=skew_angle,
    )


def build_ablation_variants(line_gray: np.ndarray) -> dict[str, np.ndarray]:
    """Generate preprocessing variants for P2.8 OCR ablation and P5.3 re-recognition."""
    raw_gray = to_grayscale(line_gray)
    clahe_img = apply_clahe(raw_gray)
    # Invert segmentation mask back to black ink on white paper for binary ablation testing
    binary_inv = build_segmentation_mask(raw_gray)
    adaptive_binary = 255 - binary_inv
    return {
        "raw_gray": raw_gray,
        "clahe": clahe_img,
        "adaptive_binary": adaptive_binary,
    }
