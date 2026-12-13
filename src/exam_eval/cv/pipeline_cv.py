"""Phase 2 (P2.7): End-to-end Computer Vision pipeline from scan/PDF to RecognizedAnswer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from exam_eval.schemas import PageImage, RecognizedAnswer, RecognizedLine
from .ingestion import ingest_document
from .layout import LayoutConfig, analyze_page_layout
from .preprocess import PreprocessConfig, preprocess_page
from .question_mapper import LineWithOptionalMarginText, group_lines_by_question
from .segmentation import LineSegment, SegmentationConfig, segment_page_lines
from .trocr_recognizer import TrOCRRecognizer


@dataclass
class CVDocumentResult:
    """Full intermediate and final outputs from running the CV pipeline on one script."""

    pages: list[PageImage]
    skipped_blank_pages: list[int]
    line_segments: list[LineSegment]
    recognized_lines: list[RecognizedLine]
    answers: list[RecognizedAnswer]


def run_cv_pipeline(
    inputs: Path | str | Sequence[Path | str],
    sheet_id: str,
    student_id: str,
    work_dir: Path | str,
    recognizer: TrOCRRecognizer,
    valid_question_numbers: set[int] | None = None,
    ignore_mcq_numbers: set[int] | None = None,
    dpi: int = 250,
    max_long_edge_px: int = 2400,
    preprocess_cfg: PreprocessConfig | None = None,
    layout_cfg: LayoutConfig | None = None,
    segmentation_cfg: SegmentationConfig | None = None,
) -> CVDocumentResult:
    """Execute ingestion -> preprocess -> layout -> segmentation -> TrOCR -> question mapping."""
    work_root = Path(work_dir)
    pages_dir = work_root / "pages"
    lines_dir = work_root / "lines"

    if isinstance(inputs, (str, Path)) and Path(inputs).suffix.lower() == ".pdf":
        from .ingestion import ingest_pdf

        pages = ingest_pdf(
            inputs,
            sheet_id=sheet_id,
            student_id=student_id,
            output_dir=pages_dir,
            dpi=dpi,
            max_long_edge_px=max_long_edge_px,
        )
    else:
        pages = ingest_document(
            inputs,
            sheet_id=sheet_id,
            student_id=student_id,
            output_dir=pages_dir,
            dpi=dpi,
        )

    skipped_blanks: list[int] = []
    all_segments: list[LineSegment] = []

    for page in pages:
        pre = preprocess_page(page.image_path, config=preprocess_cfg)
        layout = analyze_page_layout(pre.raw_gray, pre.segmentation_mask, config=layout_cfg)
        if layout.is_blank:
            skipped_blanks.append(page.page_number)
            continue

        page_segments = segment_page_lines(
            ocr_gray=pre.ocr_gray,
            layout=layout,
            sheet_id=sheet_id,
            page_number=page.page_number,
            output_dir=lines_dir,
            config=segmentation_cfg,
            raw_gray=pre.raw_gray,
        )
        all_segments.extend(page_segments)

    recognized_triples = recognizer.recognize_segments(all_segments, student_id=student_id)
    recognized_lines = [line for line, _, _ in recognized_triples]
    wrapped = [
        LineWithOptionalMarginText(line=line, margin_text=margin_txt, prefix_text=prefix_txt)
        for line, margin_txt, prefix_txt in recognized_triples
    ]

    answers = group_lines_by_question(
        wrapped,
        student_id=student_id,
        sheet_id=sheet_id,
        valid_question_numbers=valid_question_numbers,
        ignore_mcq_numbers=ignore_mcq_numbers,
    )

    return CVDocumentResult(
        pages=pages,
        skipped_blank_pages=skipped_blanks,
        line_segments=all_segments,
        recognized_lines=recognized_lines,
        answers=answers,
    )
