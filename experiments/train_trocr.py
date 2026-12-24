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
import math
import random
import shutil
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter
from torch.utils.data import DataLoader, Dataset

from eval_ocr import (
    SMHD_MANIFEST_PATH,
    collect_aligned_smhd_lines,
    compute_ocr_metrics,
    compute_per_line_cers,
)
from exam_eval.cv import TrOCRConfig, TrOCRRecognizer, pad_line_for_aspect_ratio
from exam_eval.cv.trocr_recognizer import to_rgb_pil
from exam_eval.metrics import (
    mcnemar_test,
    normalize_ocr_text_basic,
    paired_bootstrap_diff_ci,
    paired_wilcoxon_test,
)
from exam_eval.tracking import ExperimentTracker, compute_split_hash

TROCR_MODEL_PRESETS: dict[str, str] = {
    "base": "microsoft/trocr-base-handwritten",
    "large": "microsoft/trocr-large-handwritten",
}

# Direction encoding {Up, Down, Left, Right} -> 4-way one-hot vector
# Per Chandola, Ravikiran & Saluja (Array 31, 2026), Section 3.3 & Table 1.
_DIR_TO_ONEHOT: dict[str, tuple[float, float, float, float]] = {
    "U": (1.0, 0.0, 0.0, 0.0),
    "D": (0.0, 1.0, 0.0, 0.0),
    "L": (0.0, 0.0, 1.0, 0.0),
    "R": (0.0, 0.0, 0.0, 1.0),
}
STROKE_STEPS_PER_CHAR = 8
STROKE_BITS_PER_CHAR = STROKE_STEPS_PER_CHAR * 4  # 32 bits

# Canonical <=8-step stroke-direction signatures for Latin letters & digits.
# Entries for a, o, B, W, f, t, s follow Table 1 of Chandola et al. (2026) verbatim.
CHAR_STROKE_DIRECTIONS: dict[str, str] = {
    # Lowercase (a-z)
    "a": "LDRUDR",
    "b": "DDRULDR",
    "c": "LDR",
    "d": "LDRUDD",
    "e": "RLDR",
    "f": "ULRRLUR",
    "g": "LDRUDDL",
    "h": "DDURD",
    "i": "DD",
    "j": "DDL",
    "k": "DDURDLDR",
    "l": "DDR",
    "m": "DURDURD",
    "n": "DURD",
    "o": "LDRU",
    "p": "DDURDL",
    "q": "LDRUDDR",
    "r": "DUR",
    "s": "LDRDL",
    "t": "DDRLULRR",
    "u": "DRUD",
    "v": "DRU",
    "w": "DRUDRU",
    "x": "DRLUDR",
    "y": "DRUDL",
    "z": "RDR",
    # Uppercase (A-Z)
    "A": "UDLR",
    "B": "UURDLRDL",
    "C": "LDDDR",
    "D": "UUDDRDL",
    "E": "DDLRURLR",
    "F": "DDRULR",
    "G": "LDDRULR",
    "H": "DDURLRDU",
    "I": "RLDRLR",
    "J": "RLDDL",
    "K": "DDURLDR",
    "L": "DDDR",
    "M": "UUDRUDD",
    "N": "UUDRUU",
    "O": "LLDDDRRU",
    "P": "UURDL",
    "Q": "LDDRUDR",
    "R": "UURDLDR",
    "S": "LDDRDL",
    "T": "RLRDD",
    "U": "DDDRUU",
    "V": "DDDRUUU",
    "W": "DDRUDRUU",
    "X": "DRULDRDL",
    "Y": "DRULDD",
    "Z": "RRDDLLRR",
    # Digits (0-9)
    "0": "LDDRU",
    "1": "UDDLR",
    "2": "RDLDR",
    "3": "RDLDRDL",
    "4": "DRUUDD",
    "5": "LLDRDL",
    "6": "LDDRUL",
    "7": "RRDD",
    "8": "LDRDRUL",
    "9": "LDRUDDLU",
}


def encode_char_stroke_code(ch: str) -> np.ndarray:
    """Encode a single character as a fixed 32-bit binary stroke-direction vector."""
    vec = np.zeros(STROKE_BITS_PER_CHAR, dtype=np.float32)
    seq = CHAR_STROKE_DIRECTIONS.get(ch, "")
    for step_idx, direction in enumerate(seq[:STROKE_STEPS_PER_CHAR]):
        onehot = _DIR_TO_ONEHOT.get(direction)
        if onehot is not None:
            start = step_idx * 4
            vec[start : start + 4] = onehot
    return vec


def encode_token_stroke_target(token_text: str, max_chars_per_token: int = 8) -> tuple[np.ndarray, bool]:
    """Encode a decoded subword token into a 32*M binary stroke target vector.

    Returns ``(target_vector, has_encoded_char)`` where ``has_encoded_char`` indicates
    whether at least one character in the token existed in ``CHAR_STROKE_DIRECTIONS``.
    """
    cleaned = token_text.replace("Ġ", "").replace("▁", "").strip()
    chars = [c for c in cleaned if c in CHAR_STROKE_DIRECTIONS][:max_chars_per_token]
    out = np.zeros(STROKE_BITS_PER_CHAR * max_chars_per_token, dtype=np.float32)
    for idx, ch in enumerate(chars):
        start = idx * STROKE_BITS_PER_CHAR
        out[start : start + STROKE_BITS_PER_CHAR] = encode_char_stroke_code(ch)
    return out, bool(chars)


def build_stroke_target_tensor(
    label_ids: Sequence[Sequence[int]],
    tokenizer: Any,
    max_chars_per_token: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``(targets [B, T, 32*M], active_mask [B, T])`` for auxiliary stroke loss."""
    batch_size = len(label_ids)
    seq_len = max((len(row) for row in label_ids), default=0)
    feat_dim = STROKE_BITS_PER_CHAR * max_chars_per_token
    targets = np.zeros((batch_size, seq_len, feat_dim), dtype=np.float32)
    mask = np.zeros((batch_size, seq_len), dtype=bool)
    special_ids = set(getattr(tokenizer, "all_special_ids", []) or [])

    for b, row in enumerate(label_ids):
        for t, tid in enumerate(row):
            if tid == -100 or tid in special_ids:
                continue
            tok_str = tokenizer.decode([int(tid)], skip_special_tokens=True)
            vec, valid = encode_token_stroke_target(tok_str, max_chars_per_token=max_chars_per_token)
            if valid:
                targets[b, t] = vec
                mask[b, t] = True

    return torch.from_numpy(targets), torch.from_numpy(mask)


def select_decoder_supervision_layers(num_layers: int) -> list[int]:
    """Select 1-based intermediate-to-late decoder layer indices ``{L/3, 2L/3, L}``."""
    if num_layers <= 0:
        raise ValueError(f"num_layers must be positive, got {num_layers}")
    candidates = [
        max(1, round(num_layers / 3)),
        max(1, round(2 * num_layers / 3)),
        num_layers,
    ]
    return sorted(set(candidates))


class StrokeAuxHead(nn.Module):
    """Training-time-only linear head predicting 32*M stroke bits from decoder hidden states.

    Discarded after training so inference architecture and latency remain identical.
    """

    def __init__(self, hidden_size: int, max_chars_per_token: int = 8) -> None:
        super().__init__()
        self.max_chars_per_token = max_chars_per_token
        self.out_dim = STROKE_BITS_PER_CHAR * max_chars_per_token
        self.proj = nn.Linear(hidden_size, self.out_dim)

    def compute_loss(
        self,
        decoder_hidden_states: Sequence[torch.Tensor],
        layer_indices: Sequence[int],
        targets: torch.Tensor,
        active_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Average BCE-with-logits loss over selected decoder layers and active tokens."""
        valid = active_mask.bool()
        if not bool(valid.any()):
            return decoder_hidden_states[-1].sum() * 0.0

        # decoder_hidden_states[0] is embeddings; 1..L correspond to decoder layers 1..L
        max_idx = len(decoder_hidden_states) - 1
        layer_losses: list[torch.Tensor] = []
        for idx in layer_indices:
            safe_idx = min(max(1, idx), max_idx)
            h = decoder_hidden_states[safe_idx]
            logits = self.proj(h)
            layer_losses.append(
                F.binary_cross_entropy_with_logits(
                    logits[valid].float(),
                    targets[valid].float(),
                )
            )
        return torch.stack(layer_losses).mean()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def augment_handwriting_crop(
    pil_img: Image.Image,
    rng: random.Random,
    max_rotate_deg: float = 5.0,
    enable_exam_augs: bool = True,
) -> Image.Image:
    """Apply scan-realistic handwriting augmentations without hurting stroke legibility.

    Includes rotation (+/-5 deg), morphological dilation/erosion (thick vs. thin pen blend),
    mild downscale-upscale resolution jitter, synthetic ruled underline, contrast/brightness,
    and gentle Gaussian blur.
    """
    img = pil_img.convert("RGB")
    w, h = img.size

    if rng.random() < 0.6:
        angle = rng.uniform(-max_rotate_deg, max_rotate_deg)
        img = img.rotate(
            angle,
            resample=Image.Resampling.BICUBIC,
            expand=False,
            fillcolor=(255, 255, 255),
        )

    if enable_exam_augs and min(w, h) >= 16:
        # Morphological stroke-width simulation blended with original to preserve thin strokes
        morph_roll = rng.random()
        if morph_roll < 0.20:
            # Dark ink dilation (thicker pen)
            dilated = img.filter(ImageFilter.MinFilter(size=3))
            img = Image.blend(img, dilated, alpha=rng.uniform(0.35, 0.70))
        elif morph_roll < 0.35 and min(w, h) >= 28:
            # Dark ink erosion (thinner / faded pen)
            eroded = img.filter(ImageFilter.MaxFilter(size=3))
            img = Image.blend(img, eroded, alpha=rng.uniform(0.25, 0.55))

        # Mild downscale-upscale to mimic lower-DPI scans
        if rng.random() < 0.30:
            scale = rng.uniform(0.55, 0.85)
            nw = max(8, int(round(w * scale)))
            nh = max(8, int(round(h * scale)))
            img = img.resize((nw, nh), resample=Image.Resampling.BILINEAR).resize(
                (w, h), resample=Image.Resampling.BILINEAR
            )

        # Synthetic faint horizontal ruled underline near baseline
        if rng.random() < 0.25 and h >= 20:
            draw = ImageDraw.Draw(img)
            y_line = int(round(h * rng.uniform(0.76, 0.90)))
            shade = rng.randint(130, 195)
            width = 1 if rng.random() < 0.7 else 2
            draw.line([(0, y_line), (w - 1, y_line)], fill=(shade, shade, shade), width=width)

    if rng.random() < 0.5:
        img = ImageEnhance.Contrast(img).enhance(rng.uniform(0.80, 1.25))
    if rng.random() < 0.4:
        img = ImageEnhance.Brightness(img).enhance(rng.uniform(0.88, 1.14))
    if rng.random() < 0.15:
        img = img.filter(ImageFilter.GaussianBlur(radius=0.5))
    return img


def resolve_trocr_special_tokens(model_cfg: Any, tokenizer: Any) -> tuple[int, int, int]:
    """Preserve pretrained TrOCR special token IDs instead of forcing cls_token_id (0).

    Note: ``microsoft/trocr-*-handwritten`` checkpoints use ``decoder_start_token_id=2``
    (``</s>``), ``eos_token_id=2``, and ``pad_token_id=1``. Overwriting ``decoder_start_token_id``
    to ``0`` (``<s>``) mismatches pretrained weights and generation_config.json.
    """
    dec_cfg = getattr(model_cfg, "decoder", None)

    def _pick(attr: str, fallback: int) -> int:
        val = getattr(model_cfg, attr, None)
        if val is None and dec_cfg is not None:
            val = getattr(dec_cfg, attr, None)
        return int(val) if val is not None else int(fallback)

    pad_id = _pick("pad_token_id", getattr(tokenizer, "pad_token_id", 1))
    eos_id = _pick("eos_token_id", getattr(tokenizer, "eos_token_id", getattr(tokenizer, "sep_token_id", 2)))
    dec_start_id = _pick("decoder_start_token_id", eos_id)
    return dec_start_id, pad_id, eos_id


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


def _make_collate_fn(
    processor: Any,
    max_target_length: int,
    *,
    aux_stroke_loss: bool = False,
    aux_max_chars_per_token: int = 8,
):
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
        item: dict[str, torch.Tensor] = {"pixel_values": pixel_values, "labels": labels}
        if aux_stroke_loss:
            stroke_targets, stroke_mask = build_stroke_target_tensor(
                labels.tolist(),
                processor.tokenizer,
                max_chars_per_token=aux_max_chars_per_token,
            )
            item["stroke_targets"] = stroke_targets
            item["stroke_mask"] = stroke_mask
        return item

    return _collate


def _collect_split_samples(
    split: str,
    max_pages: int,
    variant: str = "clahe",
    manifest_path: Path = SMHD_MANIFEST_PATH,
    cache_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Collect aligned SMHD line crops, caching them on disk when ``cache_dir`` is set."""
    if cache_dir is not None:
        split_cache = cache_dir / f"{split}_p{max_pages}_{variant}"
        index_path = split_cache / "index.json"
        if index_path.exists():
            cached_rows = json.loads(index_path.read_text(encoding="utf-8"))
            if cached_rows and all(Path(r["crop_path"]).exists() for r in cached_rows):
                print(f"[TrOCR Cache] Loaded {len(cached_rows)} {split} lines from {split_cache}", flush=True)
                return [
                    {
                        "sample_id": r["sample_id"],
                        "line_id": r["line_id"],
                        "gt_text": r["gt_text"],
                        "crop_path": r["crop_path"],
                        "image": None,
                    }
                    for r in cached_rows
                ]

    raw_items = collect_aligned_smhd_lines(
        manifest_path=manifest_path,
        split=split,
        max_pages=max_pages,
        exclude_strikeouts=True,
    )
    items = [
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

    if cache_dir is not None and items:
        split_cache = cache_dir / f"{split}_p{max_pages}_{variant}"
        split_cache.mkdir(parents=True, exist_ok=True)
        index_rows: list[dict[str, Any]] = []
        for idx, item in enumerate(items):
            crop_p = split_cache / f"{idx:05d}.png"
            to_rgb_pil(item["image"]).save(crop_p)
            item["crop_path"] = str(crop_p)
            item["image"] = None
            index_rows.append(
                {
                    "sample_id": item["sample_id"],
                    "line_id": item["line_id"],
                    "gt_text": item["gt_text"],
                    "crop_path": str(crop_p).replace("\\", "/"),
                }
            )
        (split_cache / "index.json").write_text(json.dumps(index_rows, indent=2), encoding="utf-8")
        print(f"[TrOCR Cache] Saved {len(index_rows)} {split} lines -> {split_cache}", flush=True)

    return items


def evaluate_trocr_on_samples(
    recognizer: TrOCRRecognizer,
    samples: Sequence[dict[str, Any]],
    *,
    return_details: bool = False,
) -> dict[str, Any]:
    """Decode line samples and compute CER, capped/median CER, WER, TechErr, and failures."""
    imgs = [
        to_rgb_pil(s["image"]) if s.get("image") is not None else to_rgb_pil(s["crop_path"])
        for s in samples
    ]
    refs = [str(s["gt_text"]) for s in samples]
    preds = recognizer.recognize_batch(imgs)
    hyps = [p.text for p in preds]
    metrics = compute_ocr_metrics(refs, hyps)
    if return_details:
        return {"metrics": metrics, "refs": refs, "hyps": hyps}
    return metrics


def train_and_evaluate(
    base_model_id: str | None = None,
    model_size: str = "base",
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
    max_target_length: int = 128,
    eval_num_beams: int = 4,
    val_num_beams: int = 1,
    eval_batch_size: int = 8,
    cache_dir: Path | None = None,
    drive_backup_dir: Path | None = None,
    aux_stroke_loss: bool = False,
    aux_stroke_weight: float = 0.05,
    aux_max_chars_per_token: int = 8,
    seed: int = 42,
) -> dict[str, Any]:
    """Fine-tune TrOCR on writer-disjoint SMHD lines and compare Model 1 vs. Model 2."""
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel, get_linear_schedule_with_warmup

    if base_model_id is None:
        base_model_id = TROCR_MODEL_PRESETS[model_size]

    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(4)

    train_samples = _collect_split_samples("train", max_pages=train_pages, variant=variant, cache_dir=cache_dir)
    val_samples = _collect_split_samples("val", max_pages=val_pages, variant=variant, cache_dir=cache_dir)
    test_samples = _collect_split_samples("test", max_pages=test_pages, variant=variant, cache_dir=cache_dir)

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
                "model_size": model_size,
                "variant": variant,
                "epochs": epochs,
                "batch_size": batch_size,
                "grad_accum": grad_accum,
                "lr": lr,
                "max_target_length": max_target_length,
                "aux_stroke_loss": aux_stroke_loss,
                "aux_stroke_weight": aux_stroke_weight if aux_stroke_loss else 0.0,
                "aux_max_chars_per_token": aux_max_chars_per_token if aux_stroke_loss else 0,
                "train_lines": len(train_samples),
                "val_lines": len(val_samples),
                "test_lines": len(test_samples),
                "eval_num_beams": eval_num_beams,
                "device": device,
                "seed": seed,
                **split_hashes,
            }
        )

        def _persist_report(payload: dict[str, Any]) -> None:
            report_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
            if drive_backup_dir is not None and drive_backup_dir.exists():
                shutil.copy2(report_path, drive_backup_dir / report_path.name)

        # 1. Baseline Model 1 evaluation on held-out SMHD test split
        print(f"[TrOCR] Evaluating Model 1 ({base_model_id}) on {len(test_samples)} held-out test lines...", flush=True)
        m1_rec = TrOCRRecognizer(
            TrOCRConfig(
                model_id=base_model_id,
                num_beams=eval_num_beams,
                max_new_tokens=max_target_length,
                batch_size=max(batch_size, eval_batch_size),
                device=device,
                aspect_pad_max_ratio=10.0,
            )
        )
        m1_eval = evaluate_trocr_on_samples(m1_rec, test_samples, return_details=True)
        m1_test = m1_eval["metrics"]
        m1_refs = m1_eval["refs"]
        m1_hyps = m1_eval["hyps"]
        tracker.log_metrics({f"model1_test_{k}": v for k, v in m1_test.items() if isinstance(v, (int, float))})
        print(
            f"  [Model 1 Test] CER={m1_test['cer']:.4f} (capped={m1_test['capped_mean_cer']:.4f}, "
            f"med={m1_test['median_cer']:.4f}) WER={m1_test['wer']:.4f} TechErr={m1_test['tech_term_error_rate']:.4f}",
            flush=True,
        )
        del m1_rec
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 2. Load processor & model for fine-tuning
        processor = TrOCRProcessor.from_pretrained(base_model_id)
        model = VisionEncoderDecoderModel.from_pretrained(base_model_id)
        dec_start_id, pad_id, eos_id = resolve_trocr_special_tokens(model.config, processor.tokenizer)
        model.config.decoder_start_token_id = dec_start_id
        model.config.pad_token_id = pad_id
        model.config.eos_token_id = eos_id
        model.config.vocab_size = model.config.decoder.vocab_size
        if getattr(model, "generation_config", None) is not None:
            model.generation_config.decoder_start_token_id = dec_start_id
            model.generation_config.pad_token_id = pad_id
            model.generation_config.eos_token_id = eos_id
        # Keep FP32 master weights for safe CUDA AMP GradScaler
        model = model.float().to(device)

        aux_head: StrokeAuxHead | None = None
        aux_layers: list[int] = []
        if aux_stroke_loss:
            dec_cfg = model.config.decoder
            hidden_size = int(getattr(dec_cfg, "d_model", getattr(dec_cfg, "hidden_size", 768)))
            num_dec_layers = int(getattr(dec_cfg, "decoder_layers", getattr(dec_cfg, "num_hidden_layers", 12)))
            aux_layers = select_decoder_supervision_layers(num_dec_layers)
            aux_head = StrokeAuxHead(hidden_size=hidden_size, max_chars_per_token=aux_max_chars_per_token).float().to(device)
            print(
                f"[TrOCR] Auxiliary stroke-direction supervision ENABLED "
                f"(weight={aux_stroke_weight}, M={aux_max_chars_per_token}, layers={aux_layers}/{num_dec_layers})",
                flush=True,
            )

        train_loader = DataLoader(
            TrOCRLineDataset(train_samples, augment=True, aspect_pad_max_ratio=10.0, seed=seed),
            batch_size=batch_size,
            shuffle=True,
            collate_fn=_make_collate_fn(
                processor,
                max_target_length,
                aux_stroke_loss=aux_stroke_loss,
                aux_max_chars_per_token=aux_max_chars_per_token,
            ),
        )

        opt_params = list(model.parameters()) + (list(aux_head.parameters()) if aux_head is not None else [])
        optimizer = torch.optim.AdamW(opt_params, lr=lr, weight_decay=0.01)
        steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, grad_accum)))
        total_steps = max(1, steps_per_epoch * epochs)
        scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.startswith("cuda")))

        best_val_cer = float("inf")
        history: list[dict[str, Any]] = []
        t0 = time.perf_counter()

        for epoch in range(1, epochs + 1):
            model.train()
            if aux_head is not None:
                aux_head.train()
            running_loss = 0.0
            optimizer.zero_grad(set_to_none=True)

            for step_idx, batch in enumerate(train_loader, start=1):
                pixel_values = batch["pixel_values"].to(device)
                labels = batch["labels"].to(device)

                with torch.amp.autocast("cuda", enabled=(device.startswith("cuda"))):
                    outputs = model(
                        pixel_values=pixel_values,
                        labels=labels,
                        output_hidden_states=(aux_head is not None),
                    )
                    total_loss = outputs.loss
                    if aux_head is not None:
                        stroke_targets = batch["stroke_targets"].to(device)
                        stroke_mask = batch["stroke_mask"].to(device)
                        aux_loss = aux_head.compute_loss(
                            outputs.decoder_hidden_states,
                            aux_layers,
                            stroke_targets,
                            stroke_mask,
                        )
                        total_loss = total_loss + aux_stroke_weight * aux_loss
                    loss = total_loss / max(1, grad_accum)

                scaler.scale(loss).backward()
                running_loss += float(loss.item() * max(1, grad_accum))

                if step_idx % max(1, grad_accum) == 0 or step_idx == len(train_loader):
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
                    prev_scale = scaler.get_scale() if device.startswith("cuda") else 1.0
                    scaler.step(optimizer)
                    scaler.update()
                    if (not device.startswith("cuda")) or scaler.get_scale() >= prev_scale:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

            avg_loss = round(running_loss / max(1, len(train_loader)), 4)
            model.eval()
            val_rec = TrOCRRecognizer(
                TrOCRConfig(
                    model_id=base_model_id,
                    num_beams=val_num_beams,
                    max_new_tokens=max_target_length,
                    batch_size=max(batch_size, eval_batch_size),
                    device=device,
                    aspect_pad_max_ratio=10.0,
                ),
                processor=processor,
                model=model,
            )
            val_rec._device = device
            val_m = evaluate_trocr_on_samples(val_rec, val_samples)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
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
                f"[Epoch {epoch}/{epochs}] loss={avg_loss:.4f} | val_CER(b={val_num_beams})={val_m['cer']:.4f} | "
                f"val_WER={val_m['wer']:.4f} | TechErr={val_m['tech_term_error_rate']:.4f}",
                flush=True,
            )
            if val_m["cer"] < best_val_cer:
                best_val_cer = val_m["cer"]
                # Save only encoder-decoder model (aux_head is training-time-only -> zero inference cost)
                model.save_pretrained(best_dir)
                processor.save_pretrained(best_dir)

            _persist_report(
                {
                    "task": "P6.2_trocr_model2_smhd",
                    "status": f"in_progress_epoch_{epoch}_of_{epochs}",
                    "base_model_id": base_model_id,
                    "model_size": model_size,
                    "checkpoint_dir": str(best_dir).replace("\\", "/"),
                    "variant": variant,
                    "max_target_length": max_target_length,
                    "val_num_beams": val_num_beams,
                    "eval_num_beams": eval_num_beams,
                    "aux_stroke_loss": aux_stroke_loss,
                    "aux_stroke_weight": aux_stroke_weight if aux_stroke_loss else 0.0,
                    "aux_max_chars_per_token": aux_max_chars_per_token if aux_stroke_loss else 0,
                    "aux_layers": aux_layers,
                    "device": device,
                    "best_val_cer": round(best_val_cer, 4),
                    "split_hashes": split_hashes,
                    "history": history,
                    "model1_pretrained_test": m1_test,
                }
            )

        train_sec = round(time.perf_counter() - t0, 2)

        # 3. Reload best checkpoint and evaluate Model 2 on held-out SMHD test split
        m2_rec = TrOCRRecognizer(
            TrOCRConfig(
                model_id=str(best_dir),
                num_beams=eval_num_beams,
                max_new_tokens=max_target_length,
                batch_size=max(batch_size, eval_batch_size),
                device=device,
                aspect_pad_max_ratio=10.0,
            )
        )
        m2_eval = evaluate_trocr_on_samples(m2_rec, test_samples, return_details=True)
        m2_test = m2_eval["metrics"]
        m2_hyps = m2_eval["hyps"]
        deltas = {
            "cer_delta": round(m2_test["cer"] - m1_test["cer"], 4),
            "wer_delta": round(m2_test["wer"] - m1_test["wer"], 4),
            "tech_err_delta": round(m2_test["tech_term_error_rate"] - m1_test["tech_term_error_rate"], 4),
        }
        m1_line_cers = compute_per_line_cers(m1_refs, m1_hyps)
        m2_line_cers = compute_per_line_cers(m1_refs, m2_hyps)
        m1_exact = [normalize_ocr_text_basic(r) == normalize_ocr_text_basic(h) for r, h in zip(m1_refs, m1_hyps) if normalize_ocr_text_basic(r)]
        m2_exact = [normalize_ocr_text_basic(r) == normalize_ocr_text_basic(h) for r, h in zip(m1_refs, m2_hyps) if normalize_ocr_text_basic(r)]
        significance = {
            "paired_bootstrap_cer_diff": paired_bootstrap_diff_ci(m1_line_cers, m2_line_cers),
            "wilcoxon_cer": paired_wilcoxon_test(m1_line_cers, m2_line_cers),
            "mcnemar_exact_line_match": mcnemar_test(m1_exact, m2_exact),
        }
        tracker.log_metrics({f"model2_test_{k}": v for k, v in m2_test.items() if isinstance(v, (int, float))})
        tracker.log_metrics(deltas)
        print(
            f"  [Model 2 Test] CER={m2_test['cer']:.4f} ({deltas['cer_delta']:+.4f}) | "
            f"WER={m2_test['wer']:.4f} ({deltas['wer_delta']:+.4f}) | "
            f"Bootstrap p={significance['paired_bootstrap_cer_diff']['p_value']}",
            flush=True,
        )

        report = {
            "task": "P6.2_trocr_model2_smhd",
            "status": "completed",
            "base_model_id": base_model_id,
            "model_size": model_size,
            "checkpoint_dir": str(best_dir).replace("\\", "/"),
            "variant": variant,
            "max_target_length": max_target_length,
            "val_num_beams": val_num_beams,
            "eval_num_beams": eval_num_beams,
            "aux_stroke_loss": aux_stroke_loss,
            "aux_stroke_weight": aux_stroke_weight if aux_stroke_loss else 0.0,
            "aux_max_chars_per_token": aux_max_chars_per_token if aux_stroke_loss else 0,
            "aux_layers": aux_layers,
            "device": device,
            "train_elapsed_sec": train_sec,
            "best_val_cer": round(best_val_cer, 4),
            "split_hashes": split_hashes,
            "history": history,
            "model1_pretrained_test": m1_test,
            "model2_finetuned_test": m2_test,
            "deltas": deltas,
            "statistical_significance": significance,
        }
        _persist_report(report)
        tracker.log_artifact(report_path)
        print(f"Saved Phase 6 TrOCR report -> {report_path}", flush=True)
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune TrOCR Model 2 on SMHD aligned lines.")
    parser.add_argument("--model-size", default="base", choices=list(TROCR_MODEL_PRESETS.keys()))
    parser.add_argument("--base-model", default=None, help="Override --model-size preset with explicit HF model ID.")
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
    parser.add_argument("--max-target-length", type=int, default=128)
    parser.add_argument("--eval-num-beams", type=int, default=4)
    parser.add_argument("--val-num-beams", type=int, default=1, help="Beam width for intermediate epoch validation (1=fast greedy).")
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--cache-dir", default=None, help="Cache aligned SMHD line crops on disk for reuse across runs.")
    parser.add_argument("--drive-backup-dir", default=None, help="Optional folder to mirror incremental epoch JSON reports after every epoch.")
    parser.add_argument("--aux-stroke-loss", action="store_true", help="Enable training-time-only auxiliary stroke-direction supervision.")
    parser.add_argument("--aux-stroke-weight", type=float, default=0.05)
    parser.add_argument("--aux-max-chars-per-token", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_and_evaluate(
        base_model_id=args.base_model,
        model_size=args.model_size,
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
        max_target_length=args.max_target_length,
        eval_num_beams=args.eval_num_beams,
        val_num_beams=args.val_num_beams,
        eval_batch_size=args.eval_batch_size,
        cache_dir=Path(args.cache_dir) if args.cache_dir else None,
        drive_backup_dir=Path(args.drive_backup_dir) if args.drive_backup_dir else None,
        aux_stroke_loss=args.aux_stroke_loss,
        aux_stroke_weight=args.aux_stroke_weight,
        aux_max_chars_per_token=args.aux_max_chars_per_token,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
