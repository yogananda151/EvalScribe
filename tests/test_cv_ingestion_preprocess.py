"""Unit and real-data smoke tests for Phase 2 CV ingestion (P2.1) and preprocessing (P2.2)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from exam_eval.cv.ingestion import ingest_document, ingest_pdf
from exam_eval.cv.preprocess import (
    PreprocessConfig,
    build_ablation_variants,
    estimate_skew_angle,
    preprocess_page,
    rotate_grayscale,
)


def test_missing_or_invalid_input_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ingest_pdf(tmp_path / "missing.pdf", sheet_id="s1", student_id="stu1", output_dir=tmp_path)

    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("not a pdf", encoding="utf-8")
    with pytest.raises(ValueError):
        ingest_pdf(bad_file, sheet_id="s1", student_id="stu1", output_dir=tmp_path)


def test_deskew_recovers_synthetic_tilt(tmp_path: Path) -> None:
    canvas = np.full((600, 800), 255, dtype=np.uint8)
    for y in range(100, 500, 60):
        cv2.line(canvas, (80, y), (720, y), color=30, thickness=4)

    tilted = rotate_grayscale(canvas, 5.0)
    img_path = tmp_path / "tilted.png"
    cv2.imwrite(str(img_path), tilted)

    result = preprocess_page(
        img_path,
        PreprocessConfig(apply_denoise=False, apply_deskew=True, apply_clahe=True),
    )
    assert abs(result.skew_angle_deg + 5.0) <= 1.2
    residual_skew = estimate_skew_angle(result.ocr_gray)
    assert abs(residual_skew) <= 1.0
    assert set(np.unique(result.segmentation_mask).tolist()).issubset({0, 255})
    assert len(np.unique(result.ocr_gray)) > 2


def test_ingest_and_preprocess_real_mendeley_pdf(tmp_path: Path) -> None:
    pdf_path = Path("data/raw/mendeley/Student_Pdf/Student_1.pdf")
    if not pdf_path.exists():
        pytest.skip("Mendeley Student_1.pdf not present")

    pages = ingest_pdf(
        pdf_path=pdf_path,
        sheet_id="mendeley_s1",
        student_id="Student_1",
        output_dir=tmp_path,
        dpi=200,
    )
    assert len(pages) >= 1
    assert [p.page_number for p in pages] == list(range(1, len(pages) + 1))
    assert Path(pages[0].image_path).exists()

    pre = preprocess_page(
        pages[0].image_path,
        PreprocessConfig(apply_denoise=False, apply_deskew=True, apply_clahe=True),
    )
    assert pre.ocr_gray.shape == (pages[0].height, pages[0].width)
    assert pre.segmentation_mask.shape == (pages[0].height, pages[0].width)


def test_ingest_and_ablation_variants_on_smhd_page(tmp_path: Path) -> None:
    smhd_img = Path("data/raw/smhd_forms/Biology-0089-0159/0089.jpg")
    if not smhd_img.exists():
        pytest.skip("SMHD sample 0089.jpg not present")

    pages = ingest_document(
        smhd_img,
        sheet_id="smhd_0089",
        student_id="smhd_writer",
        output_dir=tmp_path,
    )
    assert len(pages) == 1
    pre = preprocess_page(
        pages[0].image_path,
        PreprocessConfig(apply_denoise=False, apply_deskew=True, apply_clahe=True),
    )
    variants = build_ablation_variants(pre.ocr_gray)
    assert set(variants.keys()) == {"raw_gray", "clahe", "adaptive_binary"}
    for arr in variants.values():
        assert arr.shape == pre.ocr_gray.shape
