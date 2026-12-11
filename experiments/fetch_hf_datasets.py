"""Phase 1 (P1.4): Download and inspect Hugging Face ASAG datasets.

Caches nkazi/SciEntsBank, nkazi/MohlerASAG, and Meyerger/ASAG2024 locally under
data/raw/asag_hf/, prints actual splits/columns/label summaries, and saves a JSON audit.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset

RAW_HF_DIR = Path("data/raw/asag_hf")
INTERIM_DIR = Path("data/interim")

TARGET_DATASETS = [
    ("nkazi/SciEntsBank", "scientsbank", None),
    ("nkazi/MohlerASAG", "mohler_asag", None),
    (
        "Meyerger/ASAG2024",
        "asag2024",
        {
            "train": "train.parquet",
            "validation": "validation.parquet",
            "test": "test.parquet",
        },
    ),
]


def inspect_hf_dataset(
    hf_id: str, local_slug: str, data_files: dict[str, str] | None = None
) -> dict:
    """Download, save to disk, and extract schema/split diagnostics."""
    cache_dir = RAW_HF_DIR / "hf_cache"
    save_dir = RAW_HF_DIR / local_slug
    cache_dir.mkdir(parents=True, exist_ok=True)

    load_kwargs = {"cache_dir": str(cache_dir)}
    if data_files is not None:
        load_kwargs["data_files"] = data_files

    ds_dict = load_dataset(hf_id, **load_kwargs)
    save_dir.mkdir(parents=True, exist_ok=True)
    ds_dict.save_to_disk(str(save_dir))

    splits_info = {}
    for split_name, split_ds in ds_dict.items():
        sample = split_ds[0] if len(split_ds) > 0 else {}
        sample_preview = {
            k: (v[:160] + "..." if isinstance(v, str) and len(v) > 160 else v)
            for k, v in sample.items()
        }
        extra_stats: dict = {}
        if "label" in split_ds.column_names:
            label_feat = split_ds.features.get("label")
            counts = Counter(split_ds["label"])
            if hasattr(label_feat, "int2str"):
                extra_stats["label_distribution"] = {
                    label_feat.int2str(k): v for k, v in sorted(counts.items())
                }
            else:
                extra_stats["label_distribution"] = dict(counts)
        if "data_source" in split_ds.column_names:
            extra_stats["data_source_distribution"] = dict(
                Counter(split_ds["data_source"])
            )

        splits_info[split_name] = {
            "num_rows": len(split_ds),
            "columns": split_ds.column_names,
            "features": {k: str(v) for k, v in split_ds.features.items()},
            "sample_row": sample_preview,
            **extra_stats,
        }

    return {
        "hf_id": hf_id,
        "saved_path": str(save_dir).replace("\\", "/"),
        "total_rows": sum(info["num_rows"] for info in splits_info.values()),
        "splits": splits_info,
    }


def main() -> None:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for hf_id, slug, data_files in TARGET_DATASETS:
        print(f"Loading {hf_id}...")
        info = inspect_hf_dataset(hf_id, slug, data_files=data_files)
        summary[slug] = info
        print(f"  Total rows: {info['total_rows']}")
        for s_name, s_info in info["splits"].items():
            print(f"  Split '{s_name}': {s_info['num_rows']} rows | cols={s_info['columns']}")
            if "label_distribution" in s_info:
                print(f"    labels: {s_info['label_distribution']}")
            if "data_source_distribution" in s_info:
                print(f"    sources: {s_info['data_source_distribution']}")

    out_path = INTERIM_DIR / "hf_asag_audit.json"
    out_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"Saved Hugging Face dataset audit -> {out_path}")


if __name__ == "__main__":
    main()
