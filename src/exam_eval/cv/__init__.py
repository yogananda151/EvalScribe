"""Computer Vision pipeline modules."""

from .ingestion import ingest_document, ingest_images, ingest_pdf
from .layout import LayoutConfig, PageLayout, analyze_page_layout
from .preprocess import (
    PreprocessConfig,
    PreprocessedPage,
    build_ablation_variants,
    preprocess_page,
)
from .question_mapper import (
    LineWithOptionalMarginText,
    detect_question_transition,
    group_lines_by_question,
    is_page_footer,
)
from .segmentation import LineSegment, SegmentationConfig, segment_page_lines

__all__ = [
    "LayoutConfig",
    "LineSegment",
    "LineWithOptionalMarginText",
    "PageLayout",
    "PreprocessConfig",
    "PreprocessedPage",
    "SegmentationConfig",
    "analyze_page_layout",
    "build_ablation_variants",
    "detect_question_transition",
    "group_lines_by_question",
    "ingest_document",
    "ingest_images",
    "ingest_pdf",
    "is_page_footer",
    "preprocess_page",
    "segment_page_lines",
]
