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

MODEL_PRESETS = {
    "base": "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
    "large": "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli",
}


def format_nli_premise(
    student_answer: str,
    question: str = "",
    use_question_context: bool = True,
) -> str:
    """Format student answer premise, optionally prepending exam question context."""
    ans = str(student_answer).strip()
    q = str(question).strip()
    if use_question_context and q:
        return f"Question: {q}\nStudent answer: {ans}"
    return ans


def tune_class_multipliers(
    probs: np.ndarray,
    golds: Sequence[str],
    n_passes: int = 3,
) -> list[float]:
    """Coordinate-ascent post-hoc class multipliers maximizing Macro-F1 on val split ONLY."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != len(FOUR_WAY_LABELS) or len(golds) == 0:
        return [1.0] * len(FOUR_WAY_LABELS)

    def _macro_f1(mults: np.ndarray) -> float:
        pred_idx = np.argmax(arr * mults[None, :], axis=1)
        preds = [FOUR_WAY_LABELS[int(i)] for i in pred_idx]
        return float(
            precision_recall_fscore_support(
                golds, preds, labels=FOUR_WAY_LABELS, average="macro", zero_division=0
            )[2]
        )

    best_mults = np.ones(len(FOUR_WAY_LABELS), dtype=np.float64)
    best_score = _macro_f1(best_mults)
    grid = np.linspace(0.5, 2.0, 31)

    for _ in range(max(1, n_passes)):
        improved = False
        for c in range(len(FOUR_WAY_LABELS)):
            cur_best_m = float(best_mults[c])
            for cand in grid:
                trial = best_mults.copy()
                trial[c] = float(cand)
                score = _macro_f1(trial)
                # Prefer closer-to-1.0 multiplier on exact ties to avoid spurious drift
                if score > best_score + 1e-6 or (
                    abs(score - best_score) <= 1e-6 and abs(cand - 1.0) < abs(cur_best_m - 1.0)
                ):
                    if score > best_score + 1e-6:
                        improved = True
                    best_score = score
                    cur_best_m = float(cand)
            best_mults[c] = cur_best_m
        if not improved:
            break

    return [round(float(m), 4) for m in best_mults.tolist()]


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
    """PyTorch Dataset returning (premise, reference_answer, label_id)."""

    def __init__(
        self,
        rows: Sequence[dict[str, Any]],
        use_question_context: bool = True,
    ) -> None:
        self.samples: list[tuple[str, str, int]] = []
        for r in rows:
            lbl_str = str(r["mapped_label"])
            premise = format_nli_premise(
                r["student_answer"],
                question=str(r.get("question", "")),
                use_question_context=use_question_context,
            )
            self.samples.append((premise, str(r["reference_answer"]), LABEL2ID[lbl_str]))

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


def predict_probs_on_rows(
    model: Any,
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    device: str,
    batch_size: int = 32,
    max_length: int = 320,
    use_question_context: bool = True,
) -> tuple[np.ndarray, list[str]]:
    """Run forward inference returning softmax probabilities [N, 4] and gold labels."""
    model.eval()
    loader = DataLoader(
        RubricPairDataset(rows, use_question_context=use_question_context),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=_make_collate_fn(tokenizer, max_length),
    )
    prob_chunks: list[np.ndarray] = []
    golds = [r["mapped_label"] for r in rows]

    with torch.no_grad():
        for batch in loader:
            batch.pop("labels")
            batch = {k: v.to(device) for k, v in batch.items()}
            with torch.amp.autocast("cuda", enabled=(device.startswith("cuda"))):
                logits = model(**batch).logits
            probs = torch.softmax(logits.float(), dim=-1).cpu().numpy()
            prob_chunks.append(probs)

    if not prob_chunks:
        return np.zeros((0, len(FOUR_WAY_LABELS)), dtype=np.float32), golds
    return np.concatenate(prob_chunks, axis=0), golds


def evaluate_model_on_rows(
    model: Any,
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    device: str,
    batch_size: int = 32,
    max_length: int = 320,
    use_question_context: bool = True,
    class_multipliers: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Evaluate a 4-class DeBERTa classifier on standardized SciEntsBank rows."""
    probs, golds = predict_probs_on_rows(
        model,
        tokenizer,
        rows,
        device=device,
        batch_size=batch_size,
        max_length=max_length,
        use_question_context=use_question_context,
    )
    if class_multipliers is not None:
        mults = np.asarray(class_multipliers, dtype=np.float64)[None, :]
        pred_ids = np.argmax(probs * mults, axis=1).tolist()
    else:
        pred_ids = np.argmax(probs, axis=1).tolist()
    preds = [ID2LABEL[int(i)] for i in pred_ids]
    return compute_4class_metrics(golds, preds)


def train_and_evaluate(
    base_model_id: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli",
    output_dir: Path = Path("checkpoints/nli_deberta_4way"),
    report_path: Path = Path("data/interim/phase6/nli_comparison_report.json"),
    epochs: int = 4,
    batch_size: int = 16,
    grad_accum: int = 1,
    eval_batch_size: int = 32,
    lr: float = 1.5e-5,
    weight_decay: float = 0.02,
    warmup_ratio: float = 0.1,
    max_length: int = 320,
    val_ratio: float = 0.15,
    use_class_weights: bool = True,
    use_question_context: bool = True,
    label_smoothing: float = 0.05,
    scheduler_type: str = "cosine",
    use_val_tuning: bool = True,
    max_train_samples: int = 0,
    max_test_samples: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Train 4-class DeBERTa-v3 and compare against pretrained zero-shot baseline."""
    from transformers import (
        AutoModelForSequenceClassification,
        AutoTokenizer,
        get_cosine_schedule_with_warmup,
        get_linear_schedule_with_warmup,
    )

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
                "grad_accum": grad_accum,
                "lr": lr,
                "weight_decay": weight_decay,
                "max_length": max_length,
                "use_class_weights": use_class_weights,
                "use_question_context": use_question_context,
                "label_smoothing": label_smoothing,
                "scheduler_type": scheduler_type,
                "use_val_tuning": use_val_tuning,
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
            pairs = [
                (
                    format_nli_premise(
                        r["student_answer"],
                        question=str(r.get("question", "")),
                        use_question_context=use_question_context,
                    ),
                    r["reference_answer"],
                )
                for r in rows
            ]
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
            RubricPairDataset(train_rows, use_question_context=use_question_context),
            batch_size=batch_size,
            shuffle=True,
            collate_fn=_make_collate_fn(tokenizer, max_length),
        )

        weight_tensor: torch.Tensor | None = None
        if use_class_weights:
            cw = compute_class_weights([LABEL2ID[r["mapped_label"]] for r in train_rows])
            weight_tensor = torch.tensor(cw, dtype=torch.float32, device=device)
            tracker.log_params({"class_weights": cw})
        criterion = torch.nn.CrossEntropyLoss(
            weight=weight_tensor,
            label_smoothing=max(0.0, float(label_smoothing)),
        )

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        steps_per_epoch = max(1, math.ceil(len(train_loader) / max(1, grad_accum)))
        total_steps = max(1, steps_per_epoch * epochs)
        warmup_steps = int(total_steps * warmup_ratio)
        if scheduler_type == "cosine":
            scheduler = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        else:
            scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=(device.startswith("cuda")))

        best_val_f1 = -1.0
        history: list[dict[str, Any]] = []
        t0 = time.perf_counter()

        for epoch in range(1, epochs + 1):
            model.train()
            running_loss = 0.0
            optimizer.zero_grad(set_to_none=True)
            for step_idx, batch in enumerate(train_loader, start=1):
                labels = batch.pop("labels").to(device)
                batch = {k: v.to(device) for k, v in batch.items()}

                with torch.amp.autocast("cuda", enabled=(device.startswith("cuda"))):
                    logits = model(**batch).logits
                    loss = criterion(logits, labels) / max(1, grad_accum)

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
            val_m = evaluate_model_on_rows(
                model,
                tokenizer,
                val_rows,
                device=device,
                batch_size=eval_batch_size,
                max_length=max_length,
                use_question_context=use_question_context,
            )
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

        # 3. Reload best checkpoint, optionally tune multipliers on val ONLY, then evaluate tests
        best_model = AutoModelForSequenceClassification.from_pretrained(best_dir).float().to(device)
        best_tok = AutoTokenizer.from_pretrained(best_dir)

        val_probs, val_golds = predict_probs_on_rows(
            best_model,
            best_tok,
            val_rows,
            device=device,
            batch_size=eval_batch_size,
            max_length=max_length,
            use_question_context=use_question_context,
        )
        tuned_multipliers = [1.0] * len(FOUR_WAY_LABELS)
        tuned_val_f1 = best_val_f1
        if use_val_tuning:
            tuned_multipliers = tune_class_multipliers(val_probs, val_golds)
            tuned_val_preds = [
                ID2LABEL[int(i)]
                for i in np.argmax(val_probs * np.asarray(tuned_multipliers)[None, :], axis=1)
            ]
            tuned_val_f1 = compute_4class_metrics(val_golds, tuned_val_preds)["macro_f1"]
            print(
                f"[Val Tuning] multipliers={tuned_multipliers} | val_macro_f1: "
                f"{best_val_f1:.4f} -> {tuned_val_f1:.4f}",
                flush=True,
            )

        (best_dir / "nli_posthoc_calibration.json").write_text(
            json.dumps(
                {
                    "labels": FOUR_WAY_LABELS,
                    "class_multipliers": tuned_multipliers,
                    "use_question_context": use_question_context,
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        finetuned_raw_results: dict[str, Any] = {}
        finetuned_results: dict[str, Any] = {}
        deltas: dict[str, Any] = {}
        for split_name, rows in test_splits.items():
            raw_m = evaluate_model_on_rows(
                best_model,
                best_tok,
                rows,
                device=device,
                batch_size=eval_batch_size,
                max_length=max_length,
                use_question_context=use_question_context,
            )
            finetuned_raw_results[split_name] = raw_m
            if use_val_tuning:
                fm = evaluate_model_on_rows(
                    best_model,
                    best_tok,
                    rows,
                    device=device,
                    batch_size=eval_batch_size,
                    max_length=max_length,
                    use_question_context=use_question_context,
                    class_multipliers=tuned_multipliers,
                )
            else:
                fm = raw_m
            finetuned_results[split_name] = fm
            delta_f1 = round(fm["macro_f1"] - zero_shot_results[split_name]["macro_f1"], 4)
            deltas[split_name] = {"macro_f1_delta": delta_f1}
            tracker.log_metrics(
                {
                    f"ft_raw_{split_name}_macro_f1": raw_m["macro_f1"],
                    f"ft_{split_name}_macro_f1": fm["macro_f1"],
                    f"delta_{split_name}_macro_f1": delta_f1,
                }
            )
            print(
                f"  [Fine-Tuned {split_name}] raw={raw_m['macro_f1']:.4f} | "
                f"tuned={fm['macro_f1']:.4f} (delta_vs_zs={delta_f1:+.4f})",
                flush=True,
            )

        report = {
            "task": "P6.3_deberta_4way_nli",
            "base_model_id": base_model_id,
            "checkpoint_dir": str(best_dir).replace("\\", "/"),
            "device": device,
            "train_elapsed_sec": train_sec,
            "use_question_context": use_question_context,
            "label_smoothing": label_smoothing,
            "scheduler_type": scheduler_type,
            "best_val_macro_f1": round(best_val_f1, 4),
            "tuned_val_macro_f1": round(float(tuned_val_f1), 4),
            "val_tuned_class_multipliers": tuned_multipliers,
            "split_hashes": split_hashes,
            "history": history,
            "zero_shot_baseline": zero_shot_results,
            "finetuned_4way_raw": finetuned_raw_results,
            "finetuned_4way": finetuned_results,
            "deltas": deltas,
        }
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        tracker.log_artifact(report_path)
        print(f"Saved Phase 6 NLI report -> {report_path}", flush=True)
        return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune DeBERTa-v3 4-class rubric evaluator.")
    parser.add_argument("--model-size", default="base", choices=sorted(MODEL_PRESETS.keys()))
    parser.add_argument("--base-model", default=None)
    parser.add_argument("--output-dir", default="checkpoints/nli_deberta_4way")
    parser.add_argument("--report-path", default="data/interim/phase6/nli_comparison_report.json")
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--weight-decay", type=float, default=0.02)
    parser.add_argument("--max-length", type=int, default=320)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--scheduler", default="cosine", choices=["cosine", "linear"])
    parser.add_argument("--no-question-context", action="store_true")
    parser.add_argument("--no-val-tuning", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-test-samples", type=int, default=0)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    resolved_model = args.base_model or MODEL_PRESETS[args.model_size]
    train_and_evaluate(
        base_model_id=resolved_model,
        output_dir=Path(args.output_dir),
        report_path=Path(args.report_path),
        epochs=args.epochs,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        eval_batch_size=args.eval_batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_length=args.max_length,
        use_class_weights=not args.no_class_weights,
        use_question_context=not args.no_question_context,
        label_smoothing=args.label_smoothing,
        scheduler_type=args.scheduler,
        use_val_tuning=not args.no_val_tuning,
        max_train_samples=args.max_train_samples,
        max_test_samples=args.max_test_samples,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
