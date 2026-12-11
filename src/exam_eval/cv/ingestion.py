"""Phase 2 (P2.1): Document ingestion converting PDFs and scans into ordered PageImages."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import pymupdf
from PIL import Image, ImageOps

from exam_eval.schemas import PageImage

SUPPORTED_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


def ingest_pdf(
    pdf_path: Path | str,
    sheet_id: str,
    student_id: str,
    output_dir: Path | str,
    dpi: int = 250,
    max_long_edge_px: int = 2400,
) -> list[PageImage]:
    """Rasterize a multi-page PDF into lossless ordered PNG PageImage models."""
    src = Path(pdf_path)
    if not src.exists():
        raise FileNotFoundError(f"PDF file not found: {src}")
    if src.suffix.lower() != ".pdf":
        raise ValueError(f"Expected .pdf file, got: {src.suffix}")

    out_root = Path(output_dir) / sheet_id
    out_root.mkdir(parents=True, exist_ok=True)

    pages: list[PageImage] = []
    with pymupdf.open(src) as doc:
        if len(doc) == 0:
            raise ValueError(f"PDF contains zero pages: {src}")
        for idx, page in enumerate(doc, start=1):
            base_scale = dpi / 72.0
            long_edge_pt = max(page.rect.width, page.rect.height)
            if max_long_edge_px > 0 and long_edge_pt * base_scale > max_long_edge_px:
                scale = max_long_edge_px / long_edge_pt
            else:
                scale = base_scale
            matrix = pymupdf.Matrix(scale, scale)
            pix = page.get_pixmap(matrix=matrix, colorspace=pymupdf.csRGB)
            effective_dpi = max(72, int(round(scale * 72.0)))
            out_path = out_root / f"page_{idx:03d}.png"
            pix.save(str(out_path))
            pages.append(
                PageImage(
                    sheet_id=sheet_id,
                    student_id=student_id,
                    page_number=idx,
                    image_path=str(out_path).replace("\\", "/"),
                    width=pix.width,
                    height=pix.height,
                    dpi=effective_dpi,
                )
            )
    return pages


def ingest_images(
    image_paths: Sequence[Path | str],
    sheet_id: str,
    student_id: str,
    output_dir: Path | str,
    dpi: int = 250,
    normalize_exif: bool = True,
) -> list[PageImage]:
    """Normalize an ordered sequence of scanned/photographed page images into PNGs."""
    if not image_paths:
        raise ValueError("image_paths must contain at least one image")

    out_root = Path(output_dir) / sheet_id
    out_root.mkdir(parents=True, exist_ok=True)

    pages: list[PageImage] = []
    for idx, raw_path in enumerate(image_paths, start=1):
        src = Path(raw_path)
        if not src.exists():
            raise FileNotFoundError(f"Image file not found: {src}")
        if src.suffix.lower() not in SUPPORTED_IMAGE_EXTS:
            raise ValueError(f"Unsupported image extension: {src.suffix}")

        with Image.open(src) as img:
            if normalize_exif:
                img = ImageOps.exif_transpose(img)
            rgb_img = img.convert("RGB")
            out_path = out_root / f"page_{idx:03d}.png"
            rgb_img.save(out_path, format="PNG")
            width, height = rgb_img.size

        pages.append(
            PageImage(
                sheet_id=sheet_id,
                student_id=student_id,
                page_number=idx,
                image_path=str(out_path).replace("\\", "/"),
                width=width,
                height=height,
                dpi=dpi,
            )
        )
    return pages


def ingest_document(
    inputs: Path | str | Sequence[Path | str],
    sheet_id: str,
    student_id: str,
    output_dir: Path | str,
    dpi: int = 250,
    normalize_exif: bool = True,
) -> list[PageImage]:
    """Unified entry point accepting either a single PDF or ordered page image paths."""
    if isinstance(inputs, (str, Path)):
        path = Path(inputs)
        if path.suffix.lower() == ".pdf":
            return ingest_pdf(path, sheet_id=sheet_id, student_id=student_id, output_dir=output_dir, dpi=dpi)
        return ingest_images(
            [path],
            sheet_id=sheet_id,
            student_id=student_id,
            output_dir=output_dir,
            dpi=dpi,
            normalize_exif=normalize_exif,
        )
    return ingest_images(
        inputs,
        sheet_id=sheet_id,
        student_id=student_id,
        output_dir=output_dir,
        dpi=dpi,
        normalize_exif=normalize_exif,
    )
