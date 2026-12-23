"""Phase 6 (P6.4): Generate model comparison & optional-upgrade decision memo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def _read_json(path: Path) -> dict | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def build_phase6_memo(
    nli_report_path: Path = Path("data/interim/phase6/nli_comparison_report.json"),
    trocr_report_path: Path = Path("data/interim/phase6/trocr_comparison_report.json"),
    cal_report_path: Path = Path("data/interim/calibration/phase5_calibration_report.json"),
    out_path: Path = Path("data/interim/phase6/model_comparison_memo.md"),
) -> Path:
    """Compile available Phase 5–6 results into an auditable Markdown comparison memo."""
    nli = _read_json(nli_report_path)
    trocr = _read_json(trocr_report_path)
    cal = _read_json(cal_report_path)

    lines: list[str] = [
        "# Phase 6 Model Comparison & Upgrade Decision Memo",
        "",
        "## 1. DeBERTa-v3 NLI: Zero-Shot vs. 4-Class Fine-Tuned (`P6.3`)",
        "",
    ]

    if nli:
        lines.append("| Split | Zero-Shot Macro-F1 | Fine-Tuned Macro-F1 | Delta |")
        lines.append("|---|---:|---:|---:|")
        for sp in ("test_ua", "test_uq", "test_ud"):
            zs = nli.get("zero_shot_baseline", {}).get(sp, {})
            ft = nli.get("finetuned_4way", {}).get(sp, {})
            if zs and ft:
                delta = nli.get("deltas", {}).get(sp, {}).get("macro_f1_delta", 0.0)
                lines.append(f"| `{sp}` | `{zs['macro_f1']:.4f}` | `{ft['macro_f1']:.4f}` | `{delta:+.4f}` |")
        lines.append("")
        lines.append(f"- Checkpoint: `{nli.get('checkpoint_dir')}`")
        lines.append(f"- Best Val Macro-F1: `{nli.get('best_val_macro_f1')}`")
    else:
        lines.append("_Pending Colab T4 run (`experiments/train_nli.py`)._")
    lines.append("")

    lines.extend(["## 2. TrOCR: Pretrained Model 1 vs. Fine-Tuned Model 2 (`P6.2`)", ""])
    if trocr:
        m1 = trocr.get("model1_pretrained_test", {})
        m2 = trocr.get("model2_finetuned_test", {})
        d = trocr.get("deltas", {})
        lines.append("| Metric (Held-Out SMHD Test) | Model 1 (Pretrained) | Model 2 (Fine-Tuned) | Delta |")
        lines.append("|---|---:|---:|---:|")
        lines.append(f"| CER (↓) | `{m1.get('cer', 0):.4f}` | `{m2.get('cer', 0):.4f}` | `{d.get('cer_delta', 0):+.4f}` |")
        lines.append(f"| WER (↓) | `{m1.get('wer', 0):.4f}` | `{m2.get('wer', 0):.4f}` | `{d.get('wer_delta', 0):+.4f}` |")
        lines.append(
            f"| Tech-Term Error Rate (↓) | `{m1.get('tech_term_error_rate', 0):.4f}` | "
            f"`{m2.get('tech_term_error_rate', 0):.4f}` | `{d.get('tech_err_delta', 0):+.4f}` |"
        )
        lines.append("")
        lines.append(f"- Checkpoint: `{trocr.get('checkpoint_dir')}`")
        lines.append(f"- Best Val CER: `{trocr.get('best_val_cer')}`")
    else:
        lines.append("_Pending Colab T4 run (`experiments/train_trocr.py`, requires `smhd_forms` on Drive)._")
    lines.append("")

    lines.extend(["## 3. OCR Confidence Calibration Snapshot (`P5.2`)", ""])
    if cal:
        raw_m = cal.get("metrics_on_heldout_test", {}).get("raw_1_minus_min_prob", {})
        cal_m = cal.get("metrics_on_heldout_test", {}).get("calibrated_logistic_7f", {})
        lines.append(
            f"- Held-out SMHD test (`n={cal_m.get('n', 0)}` words): "
            f"ECE `{raw_m.get('ece', 0):.4f}` → `{cal_m.get('ece', 0):.4f}`, "
            f"AUROC `{raw_m.get('auroc', 0):.4f}` → `{cal_m.get('auroc', 0):.4f}`."
        )
    else:
        lines.append("_No calibration report found locally._")
    lines.append("")

    lines.extend(
        [
            "## 4. Optional Upgrades Assessment (`P6.4`)",
            "",
            "- **YOLOv8 Layout Detector:** **Deferred** unless Mendeley batch error analysis shows OpenCV projection/margin segmentation fails on complex/unstructured answer sheets.",
            "- **LLM LoRA Fine-Tuning:** **Deferred** until >500–1,000 faculty-verified rubric-JSON evaluation pairs exist (currently using zero-shot structured prompting + deterministic Python scorer).",
            "",
        ]
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Phase 6 model comparison memo.")
    parser.add_argument("--nli-report", default="data/interim/phase6/nli_comparison_report.json")
    parser.add_argument("--trocr-report", default="data/interim/phase6/trocr_comparison_report.json")
    parser.add_argument("--cal-report", default="data/interim/calibration/phase5_calibration_report.json")
    parser.add_argument("--out", default="data/interim/phase6/model_comparison_memo.md")
    args = parser.parse_args()

    out = build_phase6_memo(
        nli_report_path=Path(args.nli_report),
        trocr_report_path=Path(args.trocr_report),
        cal_report_path=Path(args.cal_report),
        out_path=Path(args.out),
    )
    print(f"Saved Phase 6 comparison memo -> {out}")


if __name__ == "__main__":
    main()
