"""Computer Vision pipeline modules."""

from .ingestion import ingest_document, ingest_images, ingest_pdf
from .layout import LayoutConfig, PageLayout, analyze_page_layout
from .pipeline_cv import CVDocumentResult, run_cv_pipeline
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
from .trocr_recognizer import (
    TrOCRConfig,
    TrOCRPrediction,
    TrOCRRecognizer,
    aggregate_subword_confidences,
    pad_line_for_aspect_ratio,
)

__all__ = [
    "CVDocumentResult",
    "LayoutConfig",
    "LineSegment",
    "LineWithOptionalMarginText",
    "PageLayout",
    "PreprocessConfig",
    "PreprocessedPage",
    "SegmentationConfig",
    "TrOCRConfig",
    "TrOCRPrediction",
    "TrOCRRecognizer",
    "aggregate_subword_confidences",
    "analyze_page_layout",
    "build_ablation_variants",
    "detect_question_transition",
    "group_lines_by_question",
    "ingest_document",
    "ingest_images",
    "ingest_pdf",
    "is_page_footer",
    "pad_line_for_aspect_ratio",
    "preprocess_page",
    "run_cv_pipeline",
    "segment_page_lines",
]
