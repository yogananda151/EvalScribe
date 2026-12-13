"""Tests for Phase 2 layout analysis (P2.3), question mapping (P2.4), and line segmentation (P2.5)."""

from pathlib import Path

import pytest

from exam_eval.cv import (
    LayoutConfig,
    LineWithOptionalMarginText,
    PreprocessConfig,
    analyze_page_layout,
    detect_question_transition,
    group_lines_by_question,
    ingest_document,
    ingest_pdf,
    is_page_footer,
    preprocess_page,
    segment_page_lines,
)
from exam_eval.schemas import BoundingBox, RecognizedLine


def test_question_mapper_out_of_order_and_multipage() -> None:
    bbox = BoundingBox(x1=100, y1=100, x2=800, y2=145)
    sample_lines = [
        LineWithOptionalMarginText(
            line=RecognizedLine(
                line_id="l1", sheet_id="s1", question_id="UNASSIGNED", page_number=1, bbox=bbox, text="19. B", line_confidence=0.95
            )
        ),
        LineWithOptionalMarginText(
            line=RecognizedLine(
                line_id="l2", sheet_id="s1", question_id="UNASSIGNED", page_number=1, bbox=BoundingBox(x1=100, y1=200, x2=800, y2=245),
                text="21. Supervised learning uses labeled data", line_confidence=0.92
            )
        ),
        LineWithOptionalMarginText(
            line=RecognizedLine(
                line_id="l3", sheet_id="s1", question_id="UNASSIGNED", page_number=1, bbox=BoundingBox(x1=100, y1=800, x2=400, y2=840),
                text="1 / total 3", line_confidence=0.90
            )
        ),
        # Continuation of Q21 onto page 2 before Q26 starts
        LineWithOptionalMarginText(
            line=RecognizedLine(
                line_id="l4", sheet_id="s1", question_id="UNASSIGNED", page_number=2, bbox=BoundingBox(x1=100, y1=80, x2=800, y2=120),
                text="to predict unseen outputs.", line_confidence=0.89
            )
        ),
        # Out-of-order Q26 and Q25 without dot
        LineWithOptionalMarginText(
            line=RecognizedLine(
                line_id="l5", sheet_id="s1", question_id="UNASSIGNED", page_number=2, bbox=BoundingBox(x1=100, y1=200, x2=800, y2=240),
                text="26. Distinguish structured and semi-structured data.", line_confidence=0.91
            )
        ),
        LineWithOptionalMarginText(
            line=RecognizedLine(
                line_id="l6", sheet_id="s1", question_id="UNASSIGNED", page_number=2, bbox=BoundingBox(x1=100, y1=320, x2=800, y2=360),
                text="25 list out two major applications.", line_confidence=0.88
            )
        ),
        # Margin-only question number (standardized sheet layout)
        LineWithOptionalMarginText(
            margin_text="Q30",
            line=RecognizedLine(
                line_id="l7", sheet_id="s1", question_id="UNASSIGNED", page_number=2, bbox=BoundingBox(x1=150, y1=450, x2=800, y2=490),
                text="Discretization maps 1-10 and 11-20 into intervals.", line_confidence=0.93
            ),
        ),
    ]

    assert is_page_footer("1 / total 3") is True
    assert is_page_footer("2 ( total 3") is True
    assert is_page_footer("3 1 total 3") is True
    assert detect_question_transition("1-10, 11-20", valid_question_numbers=set(range(1, 36)))[0] is None

    # Prefix probe recovers misread leading digits cleanly
    qid_28, txt_28 = detect_question_transition(
        "21 . Data pre-processing is used.",
        prefix_text="28 . Data .",
        valid_question_numbers=set(range(1, 36)),
    )
    assert qid_28 == "Q28"
    assert txt_28 == "Data pre-processing is used."

    qid_30, txt_30 = detect_question_transition(
        "so-continuous attributes are discretized.",
        prefix_text="30. Cont",
        valid_question_numbers=set(range(1, 36)),
    )
    assert qid_30 == "Q30"
    assert txt_30 == "continuous attributes are discretized."

    # Bullet/dot misread in prefix must NOT override clean 3+ letter prose lines
    qid_prose, txt_prose = detect_question_transition(
        '" This model does not generalize well.',
        prefix_text="1 . This .",
        valid_question_numbers=set(range(1, 36)),
    )
    assert qid_prose is None
    assert txt_prose == '" This model does not generalize well.'

    answers = group_lines_by_question(
        sample_lines,
        student_id="Student_1",
        sheet_id="s1",
        valid_question_numbers=set(range(1, 36)),
        ignore_mcq_numbers=set(range(1, 21)),
    )
    assert [a.question_id for a in answers] == ["Q21", "Q26", "Q25", "Q30"]
    assert answers[0].page_numbers == [1, 2]
    assert "to predict unseen outputs." in answers[0].full_text
    assert "1 / total 3" not in answers[0].full_text
    assert [s.line_id for s in answers[0].char_spans] == ["l2", "l4"]


def test_real_mendeley_layout_blank_detection_and_lines(tmp_path: Path) -> None:
    pdf_path = Path("data/raw/mendeley/Student_Pdf/Student_1.pdf")
    if not pdf_path.exists():
        pytest.skip("Mendeley Student_1.pdf not present")

    pages = ingest_pdf(pdf_path, sheet_id="m1_test", student_id="Student_1", output_dir=tmp_path, dpi=200)
    assert len(pages) == 4

    # Page 2 has 15+ handwritten short-answer lines & a left margin line
    pre_p2 = preprocess_page(pages[1].image_path, PreprocessConfig(apply_denoise=False))
    layout_p2 = analyze_page_layout(pre_p2.raw_gray, pre_p2.segmentation_mask, LayoutConfig())
    assert layout_p2.is_blank is False
    assert layout_p2.left_margin_x is not None
    segs_p2 = segment_page_lines(
        pre_p2.ocr_gray, layout_p2, "m1_test", 2, tmp_path / "lines", raw_gray=pre_p2.raw_gray
    )
    assert len(segs_p2) >= 12
    assert all(Path(s.crop_path).exists() for s in segs_p2)

    # Page 4 of Student_1.pdf is a blank back-side page with faint bleed-through
    pre_p4 = preprocess_page(pages[3].image_path, PreprocessConfig(apply_denoise=False))
    layout_p4 = analyze_page_layout(pre_p4.raw_gray, pre_p4.segmentation_mask, LayoutConfig())
    assert layout_p4.is_blank is True
    segs_p4 = segment_page_lines(pre_p4.ocr_gray, layout_p4, "m1_test", 4, tmp_path / "lines")
    assert segs_p4 == []


def test_real_smhd_line_segmentation_count(tmp_path: Path) -> None:
    smhd_img = Path("data/raw/smhd_forms/Biology-0089-0159/0089.jpg")
    if not smhd_img.exists():
        pytest.skip("SMHD sample 0089.jpg not present")

    pages = ingest_document(smhd_img, sheet_id="smhd_89", student_id="w089", output_dir=tmp_path)
    pre = preprocess_page(pages[0].image_path, PreprocessConfig(apply_denoise=False))
    layout = analyze_page_layout(pre.raw_gray, pre.segmentation_mask, LayoutConfig())
    assert layout.is_blank is False
    segs = segment_page_lines(
        pre.ocr_gray, layout, "smhd_89", 1, tmp_path / "lines", raw_gray=pre.raw_gray
    )
    # 0089.txt has 16 lines; expect close line recovery (14..18)
    assert 14 <= len(segs) <= 18
