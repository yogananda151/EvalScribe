"""Phase 6 (P6.3): Fine-tune DeBERTa-v3 Cross-Encoder into a 4-class rubric evaluator.

Trains MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli on SciEntsBank train (split into
question-grouped train/val) with class-weighted cross-entropy, fp16 on CUDA, early
stopping on validation Macro-F1, and side-by-side comparison vs. zero-shot pretrained NLI
across held-out SciEntsBank splits (test_ua, test_uq, test_ud).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from sklearn.metrics import classification_report, f1_score, precision_recall_fscore_support
from torch.utils.data import DataLoader, Dataset

from eval_nlp import SCIENTSBANK_DIR, map_scientsbank_label
from exam_eval.nlp import NLIConfig, NLIVerifier
from exam_eval.schemas import CriterionSupportStatus
from exam_eval.tracking import ExperimentTracker, compute_split_hash

FOUR_WAY_LABELS = [
    CriterionSupportStatus.SUPPORTED.value,
    CriterionSupportStatus.PARTIALLY_SUPPORTED.value,
    CriterionSupportStatus.NOT_ESTABLISHED.value,
    CriterionSupportStatus.CONTRADICTED.value,
]
LABEL2ID = {lbl: idx for idx, lbl in enumerate(FOUR_WAY_LABELS)}
ID2LABEL = {idx: lbl for idx, lbl in enumerate(FOUR_WAY_LABELS)}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def prepare_scientsbank_splits(
    train_rows: Sequence[dict[str, Any]],
    val_ratio: float = 0.15,
    seed: int = 42,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Create leak-free question-grouped train/val split from SciEntsBank train rows."""
    rng = random.Random(seed)
    unique_qs = sorted({str(r.get("question", "")).strip() for r in train_rows})

    if len(unique_qs) >= 5:
        shuffled_qs = list(unique_qs)
        rng.shuffle(shuffled_qs)
        n_val_q = max(1, int(round(len(shuffled_qs) * val_ratio)))
        val_qs = set(shuffled_qs[:n_val_q])
        tr = [dict(r) for r in train_rows if str(r.get("question", "")).strip() not in val_qs]
        va = [dict(r) for r in train_rows if str(r.get("question", "")).strip() in val_qs]
        if tr and va:
            return tr, va

    # Fallback row-level shuffle when fewer than 5 distinct questions are supplied
    indices = list(range(len(train_rows)))
    rng.shuffle(indices)
    n_val = max(1, int(round(len(indices) * val_ratio))) if len(indices) > 1 else 0
    val_idx = set(indices[:n_val])
    tr = [dict(train_rows[i]) for i in range(len(train_rows)) if i not in val_idx]
    va = [dict(train_rows[i]) for i in range(len(train_rows)) if i in val_idx]
    return tr, va


def compute_class_weights(label_ids: Sequence[int], num_classes: int = 4) -> list[float]:
    """Compute smoothed inverse-frequency weights so rare classes (contradicted) stay balanced."""
    counts = Counter(label_ids)
    total = max(1, len(label_ids))
    weights: list[float] = []
    for c in range(num_classes):
        cnt = counts.get(c, 0)
        if cnt == 0:
            weights.append(1.0)
        else:
            raw_w = total / (num_classes * float(cnt))
            weights.append(round(min(4.0, max(0.25, raw_w)), 4))
    return weights


def compute_4class_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
) -> dict[str, Any]:
    """Compute Macro-P/R/F1, Binary-Supported-F1, and per-class F1 breakdown."""
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=FOUR_WAY_LABELS, average="macro", zero_division=0
    )
    y_true_bin = [1 if y == CriterionSupportStatus.SUPPORTED.value else 0 for y in y_true]
    y_pred_bin = [1 if y == CriterionSupportStatus.SUPPORTED.value else 0 for y in y_pred]
    bin_f1 = float(f1_score(y_true_bin, y_pred_bin, zero_division=0))
    report = classification_report(
        y_true, y_pred, labels=FOUR_WAY_LABELS, output_dict=True, zero_division=0
    )
    return {
        "n": len(y_true),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "binary_supported_f1": round(bin_f1, 4),
        "per_class_f1": {lbl: round(float(report[lbl]["f1-score"]), 4) for lbl in FOUR_WAY_LABELS},
    }


class RubricPairDataset(Dataset):
    """PyTorch Dataset returning (student_answer, reference_answer, label_id)."""

    def __init__(self, rows: Sequence[dict[str, Any]]) -> None:
        self.samples: list[tuple[str, str, int]] = []
        for r in rows:
            lbl_str = str(r["mapped_label"])
            self.samples.append(
                (str(r["student_answer"]), str(r["reference_answer"]), LABEL2ID[lbl_str])
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[str, str, int]:
        return self.samples[idx]


def _make_collate_fn(tokenizer: Any, max_length: int):
    def _collate(batch: Sequence[tuple[str, str, int]]) -> dict[str, torch.Tensor]:
        premises = [b[0] for b in batch]
        hypotheses = [b[1] for b in batch]
        labels = torch.tensor([b[2] for b in batch], dtype=torch.long)
        encoded = tokenizer(
            premises,
            hypotheses,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded["labels"] = labels
        return encoded

    return _collate


def _load_scientsbank_dict(data_dir: Path = SCIENTSBANK_DIR):
    from datasets import load_dataset, load_from_disk

    if data_dir.exists():
        return load_from_disk(str(data_dir))
    return load_dataset("nkazi/SciEntsBank")


def _extract_rows(ds_split: Any, max_samples: int = 0, seed: int = 42) -> list[dict[str, Any]]:
    if max_samples > 0 and max_samples < len(ds_split):
        ds_split = ds_split.shuffle(seed=seed).select(range(max_samples))
    label_feat = ds_split.features["label"]
    rows: list[dict[str, Any]] = []
    for row in ds_split:
        lbl_raw = label_feat.int2str(int(row["label"]))
        rows.append(
            {
                "id": str(row.get("id", len(rows))),
                "question": str(row.get("question", "")),
                "reference_answer": str(row["reference_answer"]),
                "student_answer": str(row["student_answer"]),
                "mapped_label": map_scientsbank_label(lbl_raw),
            }
        )
    return rows


def evaluate_model_on_rows(
    model: Any,
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    device: str,
    batch_size: int = 32,
    max_length: int = 256,
) -> dict[str, Any]:
    """Evaluate a 4-class DeBERTa classifier on standardized SciEntsBank rows."""
    model.eval()
    loader = DataLoader(
        RubricPairDataset(rows),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_make_collate_fn(tokenizer, max_length),
    )
    preds: list[str] = []
    golds = [r["mapped_label"] for r in rows]

    with torch.no_grad():
        for batch in loader:
            labels = batch.pop("labels")
            _ = labels
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=(device.startswith("cuda"))):
                logits = model(**batch).logits
            pred_ids = torch.argmax(logits, dim=-1).cpu().tolist()
            preds.extend(ID2LABEL[int(i)] for i in pred_ids)

    return compute_4class_metrics(golds, preds)


def train_and_evaluate(
    base_model_id: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
    output_dir: Path = Path("checkpoints/nli_deberta_4way"),
    report_path: Path = Path("data/interim/phase6/nli_comparison_report.json"),
    epochs: int = 4,
    batch_size: int = 16,
    eval_batch_size: int = 32,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    warmup_ratio: float = 0.1,
    max_length: int = 256,
    val_ratio: float = 0.15,
    use_class_weights: bool = True,
    max_train_samples: int = 0,
    max_test_samples: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Train 4-class DeBERTa-v3 and compare against pretrained zero-shot baseline."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch.set_num_threads(4)

    ds_dict = _load_scientsbank_dict()
    all_train_rows = _extract_rows(ds_dict["train"], max_samples=max_train_samples, seed=seed)
    train_rows, val_rows = prepare_scientsbank_splits(all_train_rows, val_ratio=val_ratio, seed=seed)

    test_splits: dict[str, list[dict[str, Any]]] = {}
    for split_name in ("test_ua", "test_uq", "test_ud"):
        if split_name in ds_dict:
            test_splits[split_name] = _extract_rows(
                ds_dict[split_name], max_samples=max_test_samples, seed=seed
            )

    split_hashes = {
        "train_hash": compute_split_hash([r["id"] for r in train_rows]),
        "val_hash": compute_split_hash([r["id"] for r in val_rows]),
        **{
            f"{k}_hash": compute_split_hash([r["id"] for r in v])
            for k, v in test_splits.items()
        },
    }

    best_dir = output_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)
    report_path.parent.mkdir(parents=True, exist_ok=True)

    with ExperimentTracker(experiment_name="evalscribe_phase6_nli", run_name="deberta_4way_scientsbank") as tracker:
        tracker.log_params(
            {
                "base_model_id": base_model_id,
                "epochs": epochs,
                "batch_size": batch_size,
                "lr": lr,
                "weight_decay": weight_decay,
                "max_length": max_length,
                "use_class_weights": use_class_weights,
                "train_n": len(train_rows),
                "val_n": len(val_rows),
                "device": device,
                "seed": seed,
                **split_hashes,
            }
        )

        # 1. Zero-shot 3-class baseline across held-out test splits
        print(f"[NLI] Evaluating zero-shot baseline ({base_model_id}) on {device}...", flush=True)
        zs_verifier = NLIVerifier(NLIConfig(model_id=base_model_id, batch_size=eval_batch_size, max_length=max_length, device=device))
        zero_shot_results: dict[str, Any] = {}
        for split_name, rows in test_splits.items():
            pairs = [(r["student_answer"], r["reference_answer"]) for r in rows]
            zs_preds = [p.predicted_status.value for p in zs_verifier.verify_pairs(pairs)]
            zero_shot_results[split_name] = compute_4class_metrics([r["mapped_label"] for r in rows], zs_preds)
            print(f"  [Zero-Shot {split_name}] Macro-F1={zero_shot_results[split_name]['macro_f1']:.4f}", flush=True)
            tracker.log_metrics({f"zs_{split_name}_macro_f1": zero_shot_results[split_name]["macro_f1"]})
        del zs_verifier
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # 2. Initialize 4-class model in FP32 master weights for safe CUDA AMP GradScaler
        tokenizer = AutoTokenizer.from_pretrained(base_model_id)
        model = AutoModelForSequenceClassification.from_pretrained(
            base_model_id,
            num_labels=4,
            id2label=ID2LABEL,
            label2id=LABEL2ID,
            ignore_mismatched_sizes=True,
        ).float().to(device)

        train_loader = DataLoader(
            RubricPairDataset(train_rows),
            batch_size=batch_size,
            shuffle=True,
            collate_fn=_make_collate_fn(tokenizer, max_length),
        )

        weight_tensor: torch.Tensor | None = None
        if use_class_weights:
            cw = compute_class_weights([LABEL2ID[r["mapped_label"]] for r in train_rows])
            weight_tensor = torch.tensor(cw, dtype=torch.float32, device=device)
            tracker.log_params({"class_weights": cw})
        criterion = torch.nn.CrossEntropyLoss(weight=weight_tensor)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        total_steps = max(1, len(train_loader) * epochs)
        warmup_steps = int(total_steps * warmup_ratio)
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.startswith("cuda")))

        best_val_f1 = -1.0
        history: list[dict[str, Any]] = []
        t0 = time.perf_counter()

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            for batch in train_loader:
                labels = batch.pop("labels").to(device)
                batch = {k: v.to(device) for k, v in batch.items()}
                optimizer.zero_grad(set_to_none=True)

                with torch.amp.autocast("cuda", enabled=(device.startswith("cuda"))):
                    logits = model(**batch).logits
                    loss = criterion(logits, labels)

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                running_loss += float(loss.item())

            avg_loss = round(running_loss / max(1, len(train_loader)), 4)
            val_m = evaluate_model_on_rows(model, tokenizer, val_rows, device=device, batch_size=eval_batch_size, max_length=max_length)
            ep_row = {"epoch": epoch, "train_loss": avg_loss, "val": val_m}
            history.append(ep_row)
            tracker.log_metrics(
                {
                    "train_loss": avg_loss,
                    "val_macro_f1": val_m["macro_f1"],
                    "val_binary_supported_f1": val_m["binary_supported_f1"],
                },
                step=epoch,
            )
            print(
                f"[Epoch {epoch}/{epochs}] loss={avg_loss:.4f} | val_macro_f1={val_m['macro_f1']:.4f} | "
                f"per_class={val_m['per_class_f1']}",
                flush=True,
            )
            if val_m["macro_f1"] > best_val_f1:
                best_val_f1 = val_m["macro_f1"]
                model.save_pretrained(best_dir)
                tokenizer.save_pretrained(best_dir)

        train_sec = round(time.perf_counter() - t0, 2)

        # 3. Reload best checkpoint and evaluate on all held-out test splits
        best_model = AutoModelForSequenceClassification.from_pretrained(best_dir).to(device)
        best_tok = AutoTokenizer.from_pretrained(best_dir)
        finetuned_results: dict[str, Any] = {}
        deltas: dict[str, Any] = {}
        for split_name, rows in test_splits.items():
            fm = evaluate_model_on_rows(best_model, best_tok, rows, device=device, batch_size=eval_batch_size, max_length=max_length)
            finetuned_results[split_name] = fm
            delta_f1 = round(fm["macro_f1"] - zero_shot_results[split_name]["macro_f1"], 4)
            deltas[split_name] = {"macro_f1_delta": delta_f1}
            tracker.log_metrics(
                {
                    f"ft_{split_name}_macro_f1": fm["macro_f1"],
                    f"delta_{split_name}_macro_f1": delta_f1,
                }
            )
            print(
                f"  [Fine-Tuned {split_name}] Macro-F1={fm['macro_f1']:.4f} (delta={delta_f1:+.4f})",
                flush=True,
            )

        report = {
            "task": "P6.3_deberta_4way_nli",
            "base_model_id": base_model_id,
            "checkpoint_dir": str(best_dir).replace("\\", "/"),
            "device": device,
            "train_elapsed_sec": train_sec,
            "best_val_macro_f1": round(best_val_f1, 4),
            "split_hashes": split_hashes,
            "history": history,
            "zero_shot_baseline": zero_shot_results,
            "finetuned_4way": finetuned_results,
            "deltas": deltas,
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tracker.log_artifact(report_path)
        print(f"Saved Phase 6 NLI report -> {report_path}", flush=True)
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune DeBERTa-v3 4-class rubric evaluator.")
    parser.add_argument("--base-model", default="MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli")
    parser.add_argument("--output-dir", default="checkpoints/nli_deberta_4way")
    parser.add_argument("--report-path", default="data/interim/phase6/nli_comparison_report.json")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_and_evaluate(
        base_model_id=args.base_model,
        output_dir=Path(args.output_dir),
        report_path=Path(args.report_path),
        epochs=args.epochs,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        max_length=args.max_length,
        use_class_weights=not args.no_class_weights,
        max_train_samples=args.max_train_samples,
        max_test_samples=args.max_test_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
