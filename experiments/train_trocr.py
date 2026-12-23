"""Phase 6 (P6.2): Fine-tune TrOCR (Model 2) on exam-domain handwritten line crops.

Uses writer/page-disjoint SMHD splits (plus optional manually transcribed Mendeley crops CSV
exported by experiments/export_mendeley_crops.py). Applies gentle handwriting-preserving
augmentations, fp16 mixed precision on CUDA, epoch-wise validation CER monitoring with best
checkpoint saving, and side-by-side Model 1 vs. Model 2 evaluation on held-out SMHD test.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset

from eval_ocr import SMHD_MANIFEST_PATH, collect_aligned_smhd_lines, compute_ocr_metrics
from exam_eval.cv import TrOCRConfig, TrOCRRecognizer, pad_line_for_aspect_ratio
from exam_eval.cv.trocr_recognizer import to_rgb_pil
from exam_eval.tracking import ExperimentTracker, compute_split_hash


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def augment_handwriting_crop(
    pil_img: Image.Image,
    rng: random.Random,
    max_rotate_deg: float = 1.5,
) -> Image.Image:
    """Apply subtle scan-realistic augmentations without hurting handwritten stroke legibility."""
    img = pil_img.convert("RGB")
    if rng.random() < 0.6:
        angle = rng.uniform(-max_rotate_deg, max_rotate_deg)
        img = img.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False, fillcolor=(255, 255, 255))
    if rng.random() < 0.5:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.85, 1.20))
    if rng.random() < 0.4:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.90, 1.12))
    if rng.random() < 0.15:
        img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
    return img


def build_label_tensor(
    token_ids: Sequence[Sequence[int]],
    pad_token_id: int,
) -> torch.Tensor:
    """Mask tokenizer pad tokens with -100 so padding contributes zero cross-entropy loss."""
    labels = torch.tensor(token_ids, dtype=torch.long)
    labels[labels == pad_token_id] = -100
    return labels


def load_extra_csv_samples(csv_path: Path | str) -> list[dict[str, Any]]:
    """Load manually transcribed line crops from export_mendeley_crops.py CSV template."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Extra transcription CSV not found: {path}")
    samples: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            gt = (row.get("ground_truth_text") or "").strip()
            crop_p = (row.get("crop_path") or "").strip()
            if not gt or not crop_p or not Path(crop_p).exists():
                continue
            samples.append(
                {
                    "sample_id": (row.get("student_id") or "mendeley").strip(),
                    "line_id": (row.get("line_id") or f"extra_{len(samples)}").strip(),
                    "gt_text": gt,
                    "crop_path": crop_p,
                    "image": None,
                }
            )
    return samples


class TrOCRLineDataset(Dataset):
    """Dataset yielding RGB line images (CLAHE-safe) and target text strings."""

    def __init__(
        self,
        samples: Sequence[dict[str, Any]],
        augment: bool = False,
        aspect_pad_max_ratio: float | None = 10.0,
        seed: int = 42,
    ) -> None:
        self.samples = list(samples)
        self.augment = augment
        self.aspect_pad_max_ratio = aspect_pad_max_ratio
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[Image.Image, str]:
        s = self.samples[idx]
        if s.get("image") is not None:
            img = to_rgb_pil(s["image"])
        else:
            img = to_rgb_pil(s["crop_path"])
        img = pad_line_for_aspect_ratio(img, max_aspect_ratio=self.aspect_pad_max_ratio)
        if self.augment:
            img = augment_handwriting_crop(img, self.rng)
        return img, str(s["gt_text"])


def _make_collate_fn(processor: Any, max_target_length: int):
    pad_id = processor.tokenizer.pad_token_id

    def _collate(batch: Sequence[tuple[Image.Image, str]]) -> dict[str, torch.Tensor]:
        images = [b[0] for b in batch]
        texts = [b[1] for b in batch]
        pixel_values = processor(images=images, return_tensors="pt").pixel_values
        tok_out = processor.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_target_length,
            return_tensors="pt",
        )
        labels = build_label_tensor(tok_out.input_ids.tolist(), pad_token_id=pad_id)
        return {"pixel_values": pixel_values, "labels": labels}

    return _collate


def _collect_split_samples(
    split: str,
    max_pages: int,
    variant: str = "clahe",
    manifest_path: Path = SMHD_MANIFEST_PATH,
) -> list[dict[str, Any]]:
    raw_items = collect_aligned_smhd_lines(
        manifest_path=manifest_path,
        split=split,
        max_pages=max_pages,
        exclude_strikeouts=True,
    )
    return [
        {
            "sample_id": r["sample_id"],
            "line_id": r["line_id"],
            "gt_text": r["gt_text"],
            "image": r["variants"][variant],
            "crop_path": None,
        }
        for r in raw_items
        if r["gt_text"].strip()
    ]


def evaluate_trocr_on_samples(
    recognizer: TrOCRRecognizer,
    samples: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Decode line samples and compute CER, WER, and Technical-Term Error Rate."""
    imgs = [
        to_rgb_pil(s["image"]) if s.get("image") is not None else to_rgb_pil(s["crop_path"])
        for s in samples
    ]
    refs = [str(s["gt_text"]) for s in samples]
    preds = recognizer.recognize_batch(imgs)
    hyps = [p.text for p in preds]
    return compute_ocr_metrics(refs, hyps)


def train_and_evaluate(
    base_model_id: str = "microsoft/trocr-base-handwritten",
    output_dir: Path = Path("checkpoints/trocr_exam_model2"),
    report_path: Path = Path("data/interim/phase6/trocr_comparison_report.json"),
    train_pages: int = 80,
    val_pages: int = 16,
    test_pages: int = 20,
    extra_train_csv: Path | None = None,
    variant: str = "clahe",
    epochs: int = 6,
    batch_size: int = 4,
    grad_accum: int = 2,
    lr: float = 3e-5,
    max_target_length: int = 64,
    eval_num_beams: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Fine-tune TrOCR on writer-disjoint SMHD lines and compare Model 1 vs. Model 2."""
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel, get_linear_schedule_with_warmup

    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(4)

    train_samples = _collect_split_samples("train", max_pages=train_pages, variant=variant)
    val_samples = _collect_split_samples("val", max_pages=val_pages, variant=variant)
    test_samples = _collect_split_samples("test", max_pages=test_pages, variant=variant)

    if extra_train_csv is not None:
        extras = load_extra_csv_samples(extra_train_csv)
        print(f"[TrOCR] Added {len(extras)} manually transcribed lines from {extra_train_csv}", flush=True)
        train_samples.extend(extras)

    if not train_samples or not val_samples or not test_samples:
        raise RuntimeError(
            f"Insufficient aligned SMHD splits (train={len(train_samples)}, "
            f"val={len(val_samples)}, test={len(test_samples)})."
        )

    split_hashes = {
        "train_hash": compute_split_hash([s["line_id"] for s in train_samples]),
        "val_hash": compute_split_hash([s["line_id"] for s in val_samples]),
        "test_hash": compute_split_hash([s["line_id"] for s in test_samples]),
    }

    best_dir = output_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with ExperimentTracker(experiment_name="evalscribe_phase6_trocr", run_name="trocr_model2_smhd") as tracker:
        tracker.log_params(
            {
                "base_model_id": base_model_id,
                "variant": variant,
                "epochs": epochs,
                "batch_size": batch_size,
                "grad_accum": grad_accum,
                "lr": lr,
                "train_lines": len(train_samples),
                "val_lines": len(val_samples),
                "test_lines": len(test_samples),
                "eval_num_beams": eval_num_beams,
                "device": device,
                "seed": seed,
                **split_hashes,
            }
        )

        # 1. Baseline Model 1 evaluation on held-out SMHD test split
        print(f"[TrOCR] Evaluating Model 1 ({base_model_id}) on {len(test_samples)} held-out test lines...", flush=True)
        m1_rec = TrOCRRecognizer(
            TrOCRConfig(
                model_id=base_model_id,
                num_beams=eval_num_beams,
                batch_size=max(4, batch_size),
                device=device,
                aspect_pad_max_ratio=10.0,
            )
        )
        m1_test = evaluate_trocr_on_samples(m1_rec, test_samples)
        tracker.log_metrics({f"model1_test_{k}": v for k, v in m1_test.items() if isinstance(v, (int, float))})
        print(f"  [Model 1 Test] CER={m1_test['cer']:.4f} WER={m1_test['wer']:.4f} TechErr={m1_test['tech_term_error_rate']:.4f}", flush=True)
        del m1_rec
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 2. Load processor & model for fine-tuning
        processor = TrOCRProcessor.from_pretrained(base_model_id)
        model = VisionEncoderDecoderModel.from_pretrained(base_model_id)
        model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
        model.config.pad_token_id = processor.tokenizer.pad_token_id
        model.config.eos_token_id = processor.tokenizer.sep_token_id
        model.config.vocab_size = model.config.decoder.vocab_size
        # Keep FP32 master weights for safe CUDA AMP GradScaler
        model = model.float().to(device)

        train_loader = DataLoader(
            TrOCRLineDataset(train_samples, augment=True, aspect_pad_max_ratio=10.0, seed=seed),
            batch_size=batch_size,
            shuffle=True,
            collate_fn=_make_collate_fn(processor, max_target_length),
        )

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = max(1, (len(train_loader) // max(1, grad_accum)) * epochs)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.startswith("cuda")))

        best_val_cer = float("inf")
        history: list[dict[str, Any]] = []
        t0 = time.perf_counter()

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            optimizer.zero_grad(set_to_none=True)

            for step_idx, batch in enumerate(train_loader, start=1):
                pixel_values = batch["pixel_values"].to(device)
                labels = batch["labels"].to(device)

                with torch.amp.autocast("cuda", enabled=(device.startswith("cuda"))):
                    outputs = model(pixel_values=pixel_values, labels=labels)
                    loss = outputs.loss / max(1, grad_accum)

                scaler.scale(loss).backward()
                running_loss += float(loss.item() * max(1, grad_accum))

                if step_idx % max(1, grad_accum) == 0 or step_idx == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            avg_loss = round(running_loss / max(1, len(train_loader)), 4)
            model.eval()
            val_rec = TrOCRRecognizer(
                TrOCRConfig(
                    model_id=base_model_id,
                    num_beams=eval_num_beams,
                    batch_size=max(4, batch_size),
                    device=device,
                    aspect_pad_max_ratio=10.0,
                ),
                processor=processor,
                model=model,
            )
            val_rec._device = device
            val_m = evaluate_trocr_on_samples(val_rec, val_samples)
            history.append({"epoch": epoch, "train_loss": avg_loss, "val": val_m})
            tracker.log_metrics(
                {
                    "train_loss": avg_loss,
                    "val_cer": val_m["cer"],
                    "val_wer": val_m["wer"],
                    "val_tech_err": val_m["tech_term_error_rate"],
                },
                step=epoch,
            )
            print(
                f"[Epoch {epoch}/{epochs}] loss={avg_loss:.4f} | val_CER={val_m['cer']:.4f} | "
                f"val_WER={val_m['wer']:.4f} | TechErr={val_m['tech_term_error_rate']:.4f}",
                flush=True,
            )
            if val_m["cer"] < best_val_cer:
                best_val_cer = val_m["cer"]
                model.save_pretrained(best_dir)
                processor.save_pretrained(best_dir)

        train_sec = round(time.perf_counter() - t0, 2)

        # 3. Reload best checkpoint and evaluate Model 2 on held-out SMHD test split
        m2_rec = TrOCRRecognizer(
            TrOCRConfig(
                model_id=str(best_dir),
                num_beams=eval_num_beams,
                batch_size=max(4, batch_size),
                device=device,
                aspect_pad_max_ratio=10.0,
            )
        )
        m2_test = evaluate_trocr_on_samples(m2_rec, test_samples)
        deltas = {
            "cer_delta": round(m2_test["cer"] - m1_test["cer"], 4),
            "wer_delta": round(m2_test["wer"] - m1_test["wer"], 4),
            "tech_err_delta": round(m2_test["tech_term_error_rate"] - m1_test["tech_term_error_rate"], 4),
        }
        tracker.log_metrics({f"model2_test_{k}": v for k, v in m2_test.items() if isinstance(v, (int, float))})
        tracker.log_metrics(deltas)
        print(
            f"  [Model 2 Test] CER={m2_test['cer']:.4f} ({deltas['cer_delta']:+.4f}) | "
            f"WER={m2_test['wer']:.4f} ({deltas['wer_delta']:+.4f})",
            flush=True,
        )

        report = {
            "task": "P6.2_trocr_model2_smhd",
            "base_model_id": base_model_id,
            "checkpoint_dir": str(best_dir).replace("\\", "/"),
            "variant": variant,
            "device": device,
            "train_elapsed_sec": train_sec,
            "best_val_cer": round(best_val_cer, 4),
            "split_hashes": split_hashes,
            "history": history,
            "model1_pretrained_test": m1_test,
            "model2_finetuned_test": m2_test,
            "deltas": deltas,
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tracker.log_artifact(report_path)
        print(f"Saved Phase 6 TrOCR report -> {report_path}", flush=True)
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune TrOCR Model 2 on SMHD aligned lines.")
    parser.add_argument("--base-model", default="microsoft/trocr-base-handwritten")
    parser.add_argument("--output-dir", default="checkpoints/trocr_exam_model2")
    parser.add_argument("--report-path", default="data/interim/phase6/trocr_comparison_report.json")
    parser.add_argument("--train-pages", type=int, default=80)
    parser.add_argument("--val-pages", type=int, default=16)
    parser.add_argument("--test-pages", type=int, default=20)
    parser.add_argument("--extra-train-csv", default=None)
    parser.add_argument("--variant", default="clahe", choices=["clahe", "raw_gray", "adaptive_binary"])
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--eval-num-beams", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_and_evaluate(
        base_model_id=args.base_model,
        output_dir=Path(args.output_dir),
        report_path=Path(args.report_path),
        train_pages=args.train_pages,
        val_pages=args.val_pages,
        test_pages=args.test_pages,
        extra_train_csv=Path(args.extra_train_csv) if args.extra_train_csv else None,
        variant=args.variant,
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        lr=args.lr,
        eval_num_beams=args.eval_num_beams,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
