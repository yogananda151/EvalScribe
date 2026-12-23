"""Lightweight CPU-safe unit tests for Phase 6 tracking, 4-class NLI, TrOCR prep, and memo."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from exam_eval.nlp import NLIVerifier
from exam_eval.nlp.nli_verifier import _resolve_model_label_map
from exam_eval.schemas import CriterionSupportStatus
from exam_eval.tracking import ExperimentTracker, compute_split_hash
from phase6_summary import build_phase6_memo
from train_nli import (
    compute_4class_metrics,
    compute_class_weights,
    format_nli_premise,
    prepare_scientsbank_splits,
    tune_class_multipliers,
)
from train_trocr import (
    augment_handwriting_crop,
    build_label_tensor,
    load_extra_csv_samples,
)


def test_experiment_tracker_logs_portable_json_and_split_hash(tmp_path: Path) -> None:
    h1 = compute_split_hash(["s2", "s1", "s3"])
    h2 = compute_split_hash(["s3", "s2", "s1"])
    assert h1 == h2
    assert len(h1) == 16

    artifact_file = tmp_path / "report.json"
    artifact_file.write_text('{"ok": true}', encoding="utf-8")

    with ExperimentTracker("test_exp", "run_1", tracking_dir=tmp_path / "mlruns") as tr:
        tr.log_params({"lr": 2e-5, "split_hash": h1})
        tr.set_tags({"phase": "6"})
        tr.log_metrics({"val_macro_f1": 0.68}, step=1)
        tr.log_artifact(artifact_file)

    index_file = tmp_path / "mlruns" / "local_experiment_log.jsonl"
    assert index_file.exists()
    record = json.loads(index_file.read_text(encoding="utf-8").strip())
    assert record["params"]["split_hash"] == h1
    assert record["metrics"]["val_macro_f1"] == pytest.approx(0.68)
    assert record["tags"]["status"] == "finished"
    assert len(record["step_metrics"]) == 1


def test_nli_verifier_supports_4class_finetuned_checkpoint() -> None:
    id2label = {
        0: "supported",
        1: "partially_supported",
        2: "not_established",
        3: "contradicted",
    }
    mode, lmap = _resolve_model_label_map(id2label)
    assert mode == "4way"
    assert lmap["partially_supported"] == 1

    class _Tok:
        def __call__(self, premises, hypotheses, **kwargs):
            return {"input_ids": torch.zeros((len(premises), 4), dtype=torch.long)}

    class _Mod:
        config = SimpleNamespace(id2label=id2label)

        def __call__(self, **kwargs):
            logits = torch.tensor([[0.2, 3.5, 0.3, -1.0], [-0.5, 0.1, 0.2, 4.0]])
            return SimpleNamespace(logits=logits)

    verifier = NLIVerifier(tokenizer=_Tok(), model=_Mod())
    res = verifier.verify_pairs([("a", "b"), ("c", "d")])
    assert res[0].predicted_status == CriterionSupportStatus.PARTIALLY_SUPPORTED
    assert res[1].predicted_status == CriterionSupportStatus.CONTRADICTED
    for item in res:
        assert abs(item.entailment_prob + item.neutral_prob + item.contradiction_prob - 1.0) < 1e-4


def test_train_nli_splits_weights_and_metrics() -> None:
    rows = [
        {"id": f"r{i}", "question": f"Q{i // 2}", "reference_answer": "ref", "student_answer": "ans", "mapped_label": "supported"}
        for i in range(12)
    ]
    tr, va = prepare_scientsbank_splits(rows, val_ratio=0.33, seed=42)
    tr_qs = {r["question"] for r in tr}
    va_qs = {r["question"] for r in va}
    assert tr and va
    assert tr_qs.isdisjoint(va_qs)

    weights = compute_class_weights([0, 0, 0, 0, 1, 2, 3])
    assert weights[0] < weights[3]

    m = compute_4class_metrics(
        ["supported", "partially_supported", "not_established", "contradicted"],
        ["supported", "partially_supported", "not_established", "supported"],
    )
    assert m["n"] == 4
    assert 0.0 < m["macro_f1"] < 1.0
    assert m["per_class_f1"]["partially_supported"] == pytest.approx(1.0)

    # Question-aware premise formatting
    q_prem = format_nli_premise("It uses energy.", question="Why does active transport need ATP?", use_question_context=True)
    assert q_prem.startswith("Question: Why does active transport need ATP?\nStudent answer: It uses energy.")
    assert format_nli_premise("It uses energy.", question="Ignored?", use_question_context=False) == "It uses energy."

    # Post-hoc validation multiplier tuning improves suppressed minority class Macro-F1
    probs = np.array([
        [0.80, 0.10, 0.05, 0.05],
        [0.55, 0.40, 0.03, 0.02],
        [0.52, 0.43, 0.03, 0.02],
        [0.05, 0.10, 0.80, 0.05],
        [0.05, 0.05, 0.10, 0.80],
    ])
    golds = ["supported", "partially_supported", "partially_supported", "not_established", "contradicted"]
    raw_f1 = compute_4class_metrics(golds, [["supported", "partially_supported", "not_established", "contradicted"][int(i)] for i in np.argmax(probs, axis=1)])["macro_f1"]
    mults = tune_class_multipliers(probs, golds)
    tuned_f1 = compute_4class_metrics(golds, [["supported", "partially_supported", "not_established", "contradicted"][int(i)] for i in np.argmax(probs * np.asarray(mults)[None, :], axis=1)])["macro_f1"]
    assert tuned_f1 > raw_f1
    assert mults[1] / mults[0] > 1.0


def test_train_trocr_augment_labels_and_extra_csv(tmp_path: Path) -> None:
    import random

    img = Image.fromarray(np.full((48, 200, 3), 255, dtype=np.uint8))
    aug = augment_handwriting_crop(img, random.Random(7))
    assert aug.size == img.size
    assert aug.mode == "RGB"

    labels = build_label_tensor([[10, 11, 1, 1], [12, 1, 1, 1]], pad_token_id=1)
    assert labels.tolist() == [[10, 11, -100, -100], [12, -100, -100, -100]]

    crop_p = tmp_path / "line.png"
    img.save(crop_p)
    csv_p = tmp_path / "extra.csv"
    with csv_p.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["student_id", "line_id", "crop_path", "ground_truth_text"])
        w.writeheader()
        w.writerow({"student_id": "s1", "line_id": "l1", "crop_path": str(crop_p), "ground_truth_text": "hello world"})
        w.writerow({"student_id": "s2", "line_id": "l2", "crop_path": str(crop_p), "ground_truth_text": ""})

    loaded = load_extra_csv_samples(csv_p)
    assert len(loaded) == 1
    assert loaded[0]["gt_text"] == "hello world"


def test_phase6_memo_builder(tmp_path: Path) -> None:
    nli_p = tmp_path / "nli.json"
    nli_p.write_text(
        json.dumps(
            {
                "checkpoint_dir": "checkpoints/nli/best",
                "best_val_macro_f1": 0.71,
                "zero_shot_baseline": {"test_ua": {"macro_f1": 0.38}},
                "finetuned_4way": {"test_ua": {"macro_f1": 0.69}},
                "deltas": {"test_ua": {"macro_f1_delta": 0.31}},
            }
        ),
        encoding="utf-8",
    )
    out_md = build_phase6_memo(
        nli_report_path=nli_p,
        trocr_report_path=tmp_path / "missing_trocr.json",
        cal_report_path=tmp_path / "missing_cal.json",
        out_path=tmp_path / "memo.md",
    )
    text = out_md.read_text(encoding="utf-8")
    assert "+0.3100" in text
    assert "Pending Colab T4 run" in text
