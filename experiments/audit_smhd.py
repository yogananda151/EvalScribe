"""Phase 1 (P1.1/P1.6): Audit SMHD-forms dataset (paired messy academic pages + line transcripts).

Pairs .jpg/.jpeg scans with .txt line-by-line transcriptions, skips Mathematics (out of scope),
flags lines containing '#' strikeout markers per SMHD Transcription rules.txt, and saves
an interim manifest with deterministic splits.
"""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

SMHD_ROOT = Path("data/raw/smhd_forms")
INTERIM_DIR = Path("data/interim")
EXCLUDED_SUBJECT_PREFIXES = ("Mathematics",)
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def clean_smhd_line(raw_line: str) -> tuple[str, bool]:
    """Strip SMHD '#' strikeout tokens while reporting whether a cross-out occurred."""
    has_strikeout = "#" in raw_line
    tokens = [tok for tok in raw_line.strip().split() if tok != "#"]
    return " ".join(tokens), has_strikeout


def audit_smhd_directory(smhd_root: Path = SMHD_ROOT, seed: int = 42) -> dict:
    """Scan SMHD-forms subdirectories and pair images with line transcriptions."""
    if not smhd_root.exists():
        raise FileNotFoundError(f"SMHD directory not found: {smhd_root}")

    records: list[dict] = []
    subject_counts = Counter()
    unpaired_images: list[str] = []
    excluded_images = 0
    total_lines = 0
    strikeout_lines = 0

    for subject_dir in sorted(p for p in smhd_root.iterdir() if p.is_dir()):
        subject_name = subject_dir.name
        if subject_name.startswith(EXCLUDED_SUBJECT_PREFIXES):
            excluded_images += sum(
                1 for f in subject_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
            )
            continue

        for img_path in sorted(
            f for f in subject_dir.iterdir() if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
        ):
            txt_path = img_path.with_suffix(".txt")
            if not txt_path.exists():
                unpaired_images.append(str(img_path).replace("\\", "/"))
                continue

            raw_lines = [
                ln.rstrip("\r\n")
                for ln in txt_path.read_text(encoding="utf-8", errors="replace").splitlines()
                if ln.strip()
            ]
            parsed_lines = []
            for idx, raw_ln in enumerate(raw_lines, start=1):
                clean_ln, has_strike = clean_smhd_line(raw_ln)
                total_lines += 1
                if has_strike:
                    strikeout_lines += 1
                parsed_lines.append(
                    {
                        "line_index": idx,
                        "raw_text": raw_ln,
                        "clean_text": clean_ln,
                        "has_strikeout": has_strike,
                    }
                )

            subject_counts[subject_name] += 1
            records.append(
                {
                    "sample_id": f"{subject_name}_{img_path.stem}",
                    "subject": subject_name,
                    "image_path": str(img_path).replace("\\", "/"),
                    "transcript_path": str(txt_path).replace("\\", "/"),
                    "num_lines": len(parsed_lines),
                    "lines": parsed_lines,
                }
            )

    # Deterministic page-level split (70/15/15) stratified simply by shuffled order
    sample_ids = [r["sample_id"] for r in records]
    rng = random.Random(seed)
    rng.shuffle(sample_ids)
    n = len(sample_ids)
    n_train = int(round(0.70 * n))
    n_val = int(round(0.15 * n))
    splits = {
        "train": sorted(sample_ids[:n_train]),
        "val": sorted(sample_ids[n_train : n_train + n_val]),
        "test": sorted(sample_ids[n_train + n_val :]),
    }

    return {
        "dataset": "smhd_forms",
        "paired_pages": len(records),
        "unpaired_images": len(unpaired_images),
        "excluded_math_images": excluded_images,
        "total_transcribed_lines": total_lines,
        "lines_with_strikeouts": strikeout_lines,
        "subject_distribution": dict(subject_counts),
        "splits": splits,
        "records": records,
    }


def main() -> None:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    manifest = audit_smhd_directory()
    out_path = INTERIM_DIR / "smhd_audit_manifest.json"
    out_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("=== SMHD-FORMS DATASET AUDIT COMPLETE ===")
    print(f"Paired exam/note pages  : {manifest['paired_pages']}")
    print(f"Unpaired images skipped : {manifest['unpaired_images']}")
    print(f"Excluded Math images    : {manifest['excluded_math_images']}")
    print(f"Total transcribed lines : {manifest['total_transcribed_lines']}")
    print(f"Lines w/ '#' strikeouts : {manifest['lines_with_strikeouts']}")
    print(f"Subject breakdown       : {manifest['subject_distribution']}")
    print(
        f"Splits                  : train={len(manifest['splits']['train'])}, "
        f"val={len(manifest['splits']['val'])}, test={len(manifest['splits']['test'])}"
    )
    print(f"Saved manifest          : {out_path}")


if __name__ == "__main__":
    main()
