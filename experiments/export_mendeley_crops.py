"""Phase 1 (P1.3) helper: Export pre-cropped line images from Mendeley scripts for easy transcription."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from exam_eval.cv import (
    LayoutConfig,
    PreprocessConfig,
    analyze_page_layout,
    ingest_pdf,
    preprocess_page,
    segment_page_lines,
)

MENDELEY_MANIFEST = Path("data/interim/mendeley_audit_manifest.json")
DEFAULT_OUT_DIR = Path("data/annotations/mendeley_crops")


def export_crops_for_split(
    split: str = "val",
    max_students: int = 8,
    out_dir: Path = DEFAULT_OUT_DIR,
    dpi: int = 200,
) -> Path:
    """Segment lines from Mendeley PDFs and export a transcription template CSV."""
    manifest = json.loads(MENDELEY_MANIFEST.read_text(encoding="utf-8"))
    target_students = manifest["splits"][split][:max_students]
    student_lookup = {s["student_id"]: s for s in manifest["students"]}

    pages_dir = out_dir / "pages"
    lines_dir = out_dir / "lines"
    csv_path = out_dir / f"mendeley_{split}_transcription_template.csv"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for sid in target_students:
        info = student_lookup[sid]
        pdf_path = info["pdf"]["pdf_path"]
        pages = ingest_pdf(
            pdf_path,
            sheet_id=sid,
            student_id=sid,
            output_dir=pages_dir,
            dpi=dpi,
            max_long_edge_px=2400,
        )
        for page in pages:
            pre = preprocess_page(page.image_path, PreprocessConfig(apply_denoise=False))
            layout = analyze_page_layout(pre.raw_gray, pre.segmentation_mask, LayoutConfig())
            if layout.is_blank:
                continue
            segs = segment_page_lines(
                ocr_gray=pre.ocr_gray,
                layout=layout,
                sheet_id=sid,
                page_number=page.page_number,
                output_dir=lines_dir,
                raw_gray=pre.raw_gray,
            )
            for seg in segs:
                rows.append(
                    {
                        "student_id": sid,
                        "sheet_id": sid,
                        "page_number": seg.page_number,
                        "line_index": seg.line_index,
                        "line_id": seg.line_id,
                        "crop_path": seg.crop_path,
                        "bbox_x1": seg.bbox.x1,
                        "bbox_y1": seg.bbox.y1,
                        "bbox_x2": seg.bbox.x2,
                        "bbox_y2": seg.bbox.y2,
                        "question_id": "",
                        "ground_truth_text": "",
                        "notes": "",
                    }
                )

    fieldnames = [
        "student_id",
        "sheet_id",
        "page_number",
        "line_index",
        "line_id",
        "crop_path",
        "bbox_x1",
        "bbox_y1",
        "bbox_x2",
        "bbox_y2",
        "question_id",
        "ground_truth_text",
        "notes",
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Exported {len(rows)} line crops across {len(target_students)} '{split}' scripts -> {csv_path}")
    return csv_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Export pre-cropped Mendeley lines for transcription.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--max-students", type=int, default=8)
    args = parser.parse_args()
    export_crops_for_split(split=args.split, max_students=args.max_students)


if __name__ == "__main__":
    main()
