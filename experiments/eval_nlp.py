"""Phase 3 (P3.4): Clean-text NLP baseline benchmark on SciEntsBank and MohlerASAG.

Evaluates pretrained Sentence-BERT (BAAI/bge-base-en-v1.5) and DeBERTa NLI
(MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli) on clean typed datasets before
connecting OCR noise or an LLM.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from datasets import load_from_disk
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import classification_report, f1_score, precision_recall_fscore_support

from exam_eval.nlp import (
    NLIConfig,
    NLIVerifier,
    RetrieverConfig,
    SemanticRetriever,
)
from exam_eval.schemas import CriterionSupportStatus

SCIENTSBANK_DIR = Path("data/raw/asag_hf/scientsbank")
MOHLER_DIR = Path("data/raw/asag_hf/mohler_asag")
OUT_DIR = Path("data/interim/nlp_eval")

SCIENTSBANK_TO_4WAY = {
    "correct": CriterionSupportStatus.SUPPORTED.value,
    "partially_correct_incomplete": CriterionSupportStatus.PARTIALLY_SUPPORTED.value,
    "irrelevant": CriterionSupportStatus.NOT_ESTABLISHED.value,
    "non_domain": CriterionSupportStatus.NOT_ESTABLISHED.value,
    "contradictory": CriterionSupportStatus.CONTRADICTED.value,
}


def map_scientsbank_label(label_name: str) -> str:
    """Map SciEntsBank 5-way label string to 4-way CriterionSupportStatus value."""
    key = label_name.strip().lower()
    if key not in SCIENTSBANK_TO_4WAY:
        raise ValueError(f"Unknown SciEntsBank label: {label_name}")
    return SCIENTSBANK_TO_4WAY[key]


def evaluate_scientsbank_nli(
    split: str = "test_ua",
    max_samples: int = 120,
    seed: int = 42,
) -> dict:
    """Benchmark pretrained NLI Cross-Encoder on stratified SciEntsBank samples."""
    ds_dict = load_from_disk(str(SCIENTSBANK_DIR))
    ds = ds_dict[split]
    label_feat = ds.features["label"]

    if max_samples > 0 and max_samples < len(ds):
        ds = ds.shuffle(seed=seed).select(range(max_samples))

    y_true = [map_scientsbank_label(label_feat.int2str(int(lbl))) for lbl in ds["label"]]
    pairs = [(row["student_answer"], row["reference_answer"]) for row in ds]

    t0 = time.perf_counter()
    verifier = NLIVerifier(NLIConfig(batch_size=8))
    nli_preds = verifier.verify_pairs(pairs)
    elapsed = round(time.perf_counter() - t0, 2)

    y_pred = [p.predicted_status.value for p in nli_preds]
    labels_order = [
        CriterionSupportStatus.SUPPORTED.value,
        CriterionSupportStatus.PARTIALLY_SUPPORTED.value,
        CriterionSupportStatus.NOT_ESTABLISHED.value,
        CriterionSupportStatus.CONTRADICTED.value,
    ]
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels_order, average="macro", zero_division=0
    )

    # Also compute binary supported-vs-not F1 (how often NLI distinguishes correct from incomplete/wrong)
    y_true_bin = [1 if y == CriterionSupportStatus.SUPPORTED.value else 0 for y in y_true]
    y_pred_bin = [1 if y == CriterionSupportStatus.SUPPORTED.value else 0 for y in y_pred]
    bin_f1 = float(f1_score(y_true_bin, y_pred_bin, zero_division=0))

    report = classification_report(
        y_true, y_pred, labels=labels_order, output_dict=True, zero_division=0
    )

    result = {
        "dataset": "nkazi/SciEntsBank",
        "split": split,
        "num_samples": len(y_true),
        "elapsed_sec": elapsed,
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "binary_supported_f1": round(bin_f1, 4),
        "per_class": {
            lbl: {
                "precision": round(report[lbl]["precision"], 4),
                "recall": round(report[lbl]["recall"], 4),
                "f1": round(report[lbl]["f1-score"], 4),
                "support": int(report[lbl]["support"]),
            }
            for lbl in labels_order
        },
    }
    print(
        f"[SciEntsBank/{split}] n={len(y_true)} | Macro-P={result['macro_precision']:.4f} | "
        f"Macro-R={result['macro_recall']:.4f} | Macro-F1={result['macro_f1']:.4f} | "
        f"Binary-Supported-F1={result['binary_supported_f1']:.4f} | {elapsed}s"
    )
    return result


def evaluate_mohler_similarity_and_nli(
    split: str = "open_ended",
    max_samples: int = 120,
    seed: int = 42,
) -> dict:
    """Compare SBERT cosine similarity vs. NLI entailment correlation on MohlerASAG."""
    ds_dict = load_from_disk(str(MOHLER_DIR))
    ds = ds_dict[split]
    if max_samples > 0 and max_samples < len(ds):
        ds = ds.shuffle(seed=seed).select(range(max_samples))

    student_texts = [row["student_answer"] for row in ds]
    ref_texts = [row["instructor_answer"] for row in ds]
    gold_scores = np.array([float(row["score_avg"]) for row in ds], dtype=np.float64)

    # 1. SBERT Cosine Similarity Baseline
    t0 = time.perf_counter()
    retriever = SemanticRetriever(RetrieverConfig())
    s_vecs = retriever.encode(student_texts)
    r_vecs = retriever.encode(ref_texts)
    cos_sims = np.clip(np.sum(s_vecs * r_vecs, axis=1), 0.0, 1.0)
    sbert_pred_scores = cos_sims * 5.0
    sbert_elapsed = round(time.perf_counter() - t0, 2)

    # 2. NLI Entailment Signal Baseline
    t1 = time.perf_counter()
    verifier = NLIVerifier(NLIConfig(batch_size=8))
    nli_preds = verifier.verify_pairs(list(zip(student_texts, ref_texts)))
    # Continuous score in [0, 1]: entailment + 0.5 * neutral - contradiction clipped to [0, 1]
    nli_signal = np.clip(
        [p.entailment_prob + 0.35 * p.neutral_prob - 0.5 * p.contradiction_prob for p in nli_preds],
        0.0,
        1.0,
    )
    nli_pred_scores = nli_signal * 5.0
    nli_elapsed = round(time.perf_counter() - t1, 2)

    def _metrics(preds: np.ndarray) -> dict[str, float]:
        r_val, _ = pearsonr(gold_scores, preds)
        rho_val, _ = spearmanr(gold_scores, preds)
        mae_val = float(np.mean(np.abs(gold_scores - preds)))
        rmse_val = float(np.sqrt(np.mean((gold_scores - preds) ** 2)))
        return {
            "pearson_r": round(float(r_val), 4),
            "spearman_rho": round(float(rho_val), 4),
            "mae_0_to_5": round(mae_val, 4),
            "rmse_0_to_5": round(rmse_val, 4),
        }

    sbert_m = _metrics(sbert_pred_scores)
    nli_m = _metrics(nli_pred_scores)
    result = {
        "dataset": "nkazi/MohlerASAG",
        "split": split,
        "num_samples": len(gold_scores),
        "sbert_cosine_baseline": {**sbert_m, "elapsed_sec": sbert_elapsed},
        "nli_signal_baseline": {**nli_m, "elapsed_sec": nli_elapsed},
    }
    print(
        f"[MohlerASAG/{split}] n={len(gold_scores)} | "
        f"SBERT r={sbert_m['pearson_r']:.4f}, MAE={sbert_m['mae_0_to_5']:.4f} ({sbert_elapsed}s) | "
        f"NLI r={nli_m['pearson_r']:.4f}, MAE={nli_m['mae_0_to_5']:.4f} ({nli_elapsed}s)"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Phase 3 NLP baselines on clean text.")
    parser.add_argument("--scientsbank-samples", type=int, default=120)
    parser.add_argument("--mohler-samples", type=int, default=120)
    parser.add_argument("--scientsbank-split", default="test_ua")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sb_res = evaluate_scientsbank_nli(
        split=args.scientsbank_split, max_samples=args.scientsbank_samples
    )
    mohler_res = evaluate_mohler_similarity_and_nli(max_samples=args.mohler_samples)

    out = {"scientsbank": sb_res, "mohler_asag": mohler_res}
    out_path = OUT_DIR / "phase3_clean_baseline.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Saved Phase 3 clean baseline report -> {out_path}")


if __name__ == "__main__":
    main()
