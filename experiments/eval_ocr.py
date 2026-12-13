"""Phase 2 (P2.8): Evaluate TrOCR Model 1 baseline and preprocessing ablations on SMHD lines.

Computes CER, WER, and Technical-Term Error Rate on line-aligned SMHD validation pages,
comparing raw_gray vs. clahe vs. adaptive_binary (and optional aspect-ratio padding).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Sequence

import jiwer

from exam_eval.cv import (
    LayoutConfig,
    PreprocessConfig,
    TrOCRConfig,
    TrOCRRecognizer,
    analyze_page_layout,
    build_ablation_variants,
    ingest_document,
    preprocess_page,
    segment_page_lines,
)

SMHD_MANIFEST_PATH = Path("data/interim/smhd_audit_manifest.json")
INTERIM_EVAL_DIR = Path("data/interim/ocr_eval")

COMMON_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "in", "on", "at", "to", "for", "of", "by", "from", "with", "as", "into",
    "and", "or", "but", "not", "no", "if", "then", "than", "that", "this",
    "these", "those", "it", "its", "they", "their", "we", "you", "he", "she",
    "can", "may", "will", "do", "does", "did", "has", "have", "had",
}


def extract_technical_terms(text: str, min_len: int = 5) -> list[str]:
    """Extract lowercase content/technical tokens for domain error-rate measurement."""
    tokens = re.findall(r"[A-Za-z0-9]+", text.lower())
    return [t for t in tokens if len(t) >= min_len and t not in COMMON_STOPWORDS]


def compute_ocr_metrics(references: Sequence[str], hypotheses: Sequence[str]) -> dict[str, float]:
    """Compute CER, WER, and Technical-Term Miss Rate across paired lines."""
    paired = [
        (r.strip(), h.strip())
        for r, h in zip(references, hypotheses)
        if r.strip()
    ]
    if not paired:
        return {"cer": 1.0, "wer": 1.0, "tech_term_error_rate": 1.0, "num_lines": 0}

    refs = [r for r, _ in paired]
    hyps = [h if h else "" for _, h in paired]

    cer_val = float(jiwer.cer(refs, hyps))
    wer_val = float(jiwer.wer(refs, hyps))

    total_terms = 0
    missed_terms = 0
    for r, h in zip(refs, hyps):
        ref_terms = extract_technical_terms(r)
        hyp_tokens = set(re.findall(r"[a-z0-9]+", h.lower()))
        for term in ref_terms:
            total_terms += 1
            if term not in hyp_tokens:
                missed_terms += 1

    tech_err = (missed_terms / total_terms) if total_terms > 0 else 0.0
    return {
        "num_lines": len(paired),
        "cer": round(cer_val, 4),
        "wer": round(wer_val, 4),
        "tech_term_error_rate": round(tech_err, 4),
        "total_tech_terms": total_terms,
    }


def collect_aligned_smhd_lines(
    manifest_path: Path = SMHD_MANIFEST_PATH,
    split: str = "val",
    max_pages: int = 2,
    exclude_strikeouts: bool = True,
    work_dir: Path = INTERIM_EVAL_DIR,
) -> list[dict]:
    """Segment SMHD pages and collect clean 1-to-1 line-aligned image-text pairs."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    target_ids = set(manifest["splits"][split])
    records = [r for r in manifest["records"] if r["sample_id"] in target_ids]

    collected: list[dict] = []
    used_pages = 0

    for rec in records:
        if used_pages >= max_pages:
            break
        sid = rec["sample_id"]
        pages = ingest_document(
            rec["image_path"], sheet_id=sid, student_id=sid, output_dir=work_dir / "pages"
        )
        pre = preprocess_page(pages[0].image_path, PreprocessConfig(apply_denoise=False))
        layout = analyze_page_layout(pre.raw_gray, pre.segmentation_mask, LayoutConfig())
        segs = segment_page_lines(
            pre.ocr_gray,
            layout,
            sheet_id=sid,
            page_number=1,
            output_dir=work_dir / "lines",
            raw_gray=pre.raw_gray,
        )
        gt_lines = rec["lines"]
        # Only take exact 1-to-1 line count matches so ground-truth alignment is unambiguous
        if len(segs) != len(gt_lines):
            continue

        used_pages += 1
        for seg, gt in zip(segs, gt_lines):
            if exclude_strikeouts and gt["has_strikeout"]:
                continue
            raw_crop = pre.raw_gray[seg.bbox.y1 : seg.bbox.y2, seg.bbox.x1 : seg.bbox.x2]
            variants = build_ablation_variants(raw_crop)
            collected.append(
                {
                    "sample_id": sid,
                    "line_id": seg.line_id,
                    "gt_text": gt["clean_text"],
                    "variants": variants,
                }
            )

    return collected


def run_ablation(
    max_pages: int = 2,
    split: str = "val",
    num_beams: int = 4,
    aspect_pad_max_ratio: float | None = None,
) -> dict:
    """Benchmark Model 1 TrOCR across raw_gray, clahe, and adaptive_binary variants."""
    samples = collect_aligned_smhd_lines(split=split, max_pages=max_pages)
    if not samples:
        raise RuntimeError("No 1-to-1 line-aligned SMHD pages found for evaluation.")

    refs = [s["gt_text"] for s in samples]
    recognizer = TrOCRRecognizer(
        TrOCRConfig(
            num_beams=num_beams,
            batch_size=4,
            aspect_pad_max_ratio=aspect_pad_max_ratio,
        )
    )

    ablation_results: dict = {
        "split": split,
        "max_pages": max_pages,
        "evaluated_lines": len(samples),
        "num_beams": num_beams,
        "aspect_pad_max_ratio": aspect_pad_max_ratio,
        "variants": {},
    }

    for variant_name in ("raw_gray", "clahe", "adaptive_binary"):
        t0 = time.perf_counter()
        imgs = [s["variants"][variant_name] for s in samples]
        preds = recognizer.recognize_batch(imgs)
        elapsed = round(time.perf_counter() - t0, 2)
        hyps = [p.text for p in preds]
        metrics = compute_ocr_metrics(refs, hyps)
        metrics["elapsed_sec"] = elapsed
        metrics["sec_per_line"] = round(elapsed / max(1, len(imgs)), 3)
        metrics["sample_predictions"] = [
            {"gt": r, "pred": h, "conf": round(p.line_confidence, 4)}
            for r, h, p in list(zip(refs, hyps, preds))[:5]
        ]
        ablation_results["variants"][variant_name] = metrics
        print(
            f"[{variant_name}] lines={metrics['num_lines']} | "
            f"CER={metrics['cer']:.4f} | WER={metrics['wer']:.4f} | "
            f"TechErr={metrics['tech_term_error_rate']:.4f} | {elapsed}s"
        )

    INTERIM_EVAL_DIR.mkdir(parents=True, exist_ok=True)
    out_path = INTERIM_EVAL_DIR / "model1_ablation_results.json"
    out_path.write_text(json.dumps(ablation_results, indent=2), encoding="utf-8")
    print(f"Saved ablation report -> {out_path}")
    return ablation_results


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Model 1 TrOCR preprocessing ablation.")
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--max-pages", type=int, default=2)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--aspect-pad-ratio", type=float, default=None)
    args = parser.parse_args()

    run_ablation(
        max_pages=args.max_pages,
        split=args.split,
        num_beams=args.num_beams,
        aspect_pad_max_ratio=args.aspect_pad_ratio,
    )


if __name__ == "__main__":
    main()
