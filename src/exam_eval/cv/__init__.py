"""Computer Vision pipeline modules."""

from .confidence import (
    ConfidenceCalibrator,
    LineInkStats,
    WordConfidenceFeatures,
    compute_calibration_metrics,
    compute_line_ink_stats,
    extract_word_uncertainty_features,
    rerecognize_answer_lines,
    rerecognize_line_with_fallback,
)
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
    "ConfidenceCalibrator",
    "LayoutConfig",
    "LineInkStats",
    "LineSegment",
    "LineWithOptionalMarginText",
    "PageLayout",
    "PreprocessConfig",
    "PreprocessedPage",
    "SegmentationConfig",
    "TrOCRConfig",
    "TrOCRPrediction",
    "TrOCRRecognizer",
    "WordConfidenceFeatures",
    "aggregate_subword_confidences",
    "analyze_page_layout",
    "build_ablation_variants",
    "compute_calibration_metrics",
    "compute_line_ink_stats",
    "detect_question_transition",
    "extract_word_uncertainty_features",
    "group_lines_by_question",
    "ingest_document",
    "ingest_images",
    "ingest_pdf",
    "is_page_footer",
    "pad_line_for_aspect_ratio",
    "preprocess_page",
    "rerecognize_answer_lines",
    "rerecognize_line_with_fallback",
    "run_cv_pipeline",
    "segment_page_lines",
]
