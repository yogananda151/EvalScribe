"""Phase 4 (P4.3): Benchmark grading baselines and criterion-grounded deterministic scoring.

Compares:
  (a) SBERT cosine-similarity-only baseline
  (b) NLI-only + deterministic Python scoring engine
  (c) Holistic direct LLM scoring baseline (when LLM_PROVIDER is configured)
  (d) Full Criterion-Grounded Pipeline (SBERT + NLI + Structured LLM + Python Scorer)
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Sequence

import numpy as np
from datasets import load_from_disk
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import cohen_kappa_score

from exam_eval.metrics import (
    bootstrap_ci_95,
    paired_bootstrap_diff_ci,
    paired_wilcoxon_test,
)
from exam_eval.nlp import (
    LLMConfig,
    LLMEvaluator,
    NLIConfig,
    NLIVerifier,
    RetrieverConfig,
    SemanticRetriever,
    clean_recognized_answer,
    wrap_clean_text_as_recognized_answer,
)
from exam_eval.nlp.llm_evaluator import strip_json_fences
from exam_eval.schemas import (
    CriterionEvaluation,
    QuestionRubric,
    RubricCriterion,
)
from exam_eval.scoring import score_question

MOHLER_DIR = Path("data/raw/asag_hf/mohler_asag")
OUT_DIR = Path("data/interim/grading_eval")


def compute_grading_metrics(
    gold_scores: Sequence[float],
    pred_scores: Sequence[float],
    max_score: float = 5.0,
) -> dict[str, float]:
    """Compute MAE, RMSE, Quadratic Weighted Kappa (QWK), Pearson r, and Spearman rho."""
    gold = np.asarray(gold_scores, dtype=np.float64)
    pred = np.asarray(pred_scores, dtype=np.float64)

    mae = float(np.mean(np.abs(gold - pred)))
    rmse = float(np.sqrt(np.mean((gold - pred) ** 2)))

    # Discretize onto 0.5-mark integer bins (0..10 for 5-mark scale) for QWK
    scale_factor = 2.0
    gold_bins = np.clip(np.rint(gold * scale_factor), 0, int(max_score * scale_factor)).astype(int)
    pred_bins = np.clip(np.rint(pred * scale_factor), 0, int(max_score * scale_factor)).astype(int)

    if len(set(gold_bins.tolist())) > 1 and len(set(pred_bins.tolist())) > 1:
        qwk = float(cohen_kappa_score(gold_bins, pred_bins, weights="quadratic"))
    else:
        qwk = 0.0

    r_val = float(pearsonr(gold, pred)[0]) if np.std(pred) > 1e-8 and np.std(gold) > 1e-8 else 0.0
    rho_val = float(spearmanr(gold, pred)[0]) if np.std(pred) > 1e-8 and np.std(gold) > 1e-8 else 0.0

    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "qwk": round(qwk, 4),
        "pearson_r": round(r_val, 4),
        "spearman_rho": round(rho_val, 4),
    }


def _holistic_llm_score(
    evaluator: LLMEvaluator,
    question: str,
    reference: str,
    student_answer: str,
    max_marks: float = 5.0,
) -> float:
    """Baseline holistic direct numeric scoring without criterion decomposition."""
    sys_prompt = "You grade student short answers directly. Return ONLY JSON: {\"score\": <float>, \"reason\": \"...\"}."
    usr_prompt = json.dumps(
        {
            "question": question,
            "reference_answer": reference,
            "student_answer": student_answer,
            "max_marks": max_marks,
        },
        indent=2,
    )
    raw = evaluator._call_provider(sys_prompt, usr_prompt)
    cleaned = strip_json_fences(raw)
    try:
        parsed = json.loads(cleaned)
        val = float(parsed["score"])
    except Exception:
        m = re.search(r"(\d+(?:\.\d+)?)", cleaned)
        val = float(m.group(1)) if m else 0.0
    return min(max_marks, max(0.0, val))


def evaluate_mohler_grading(
    max_samples: int = 50,
    seed: int = 42,
    run_llm: bool = False,
) -> dict:
    """Run grading comparison on clean ground-truth MohlerASAG open_ended responses."""
    ds = load_from_disk(str(MOHLER_DIR))["open_ended"]
    if max_samples > 0 and max_samples < len(ds):
        ds = ds.shuffle(seed=seed).select(range(max_samples))

    gold_scores = [float(row["score_avg"]) for row in ds]
    retriever = SemanticRetriever(RetrieverConfig())
    verifier = NLIVerifier(NLIConfig(batch_size=8))

    # Precompute SBERT & NLI offline baselines across samples
    sbert_preds: list[float] = []
    nli_det_preds: list[float] = []

    t_off = time.perf_counter()
    prepared_items = []

    for idx, row in enumerate(ds):
        qid = str(row["id"])
        rubric = QuestionRubric(
            question_id=qid,
            question_text=row["question"],
            reference_answer=row["instructor_answer"],
            max_marks=5.0,
            criteria=[
                RubricCriterion(
                    criterion_id=f"{qid}_C1",
                    description=row["instructor_answer"],
                    max_marks=5.0,
                    partial_credit_allowed=True,
                    partial_credit_ratio=0.5,
                )
            ],
        )
        ans = wrap_clean_text_as_recognized_answer(
            question_id=qid,
            student_id=f"mohler_{idx}",
            text=row["student_answer"],
        )
        cleaned = clean_recognized_answer(ans)
        ev = retriever.retrieve_for_question(cleaned, rubric)
        nli_map = verifier.verify_question(cleaned, rubric, ev)
        cid = rubric.criteria[0].criterion_id

        sim = ev[cid][0].similarity_score if ev[cid] else 0.0
        sbert_preds.append(round(min(5.0, max(0.0, sim * 5.0)), 4))

        nli_eval = CriterionEvaluation(
            criterion_id=cid,
            status=nli_map[cid].predicted_status,
            nli_result=nli_map[cid],
            evidence_matches=ev[cid],
            explanation="Zero-shot NLI classification.",
        )
        q_score = score_question(
            rubric=rubric,
            evaluations=[nli_eval],
            student_id=ans.student_id,
            sheet_id=ans.sheet_id,
        )
        nli_det_preds.append(q_score.awarded_marks)
        prepared_items.append((row, rubric, cleaned, ev, nli_map))

    offline_sec = round(time.perf_counter() - t_off, 2)

    sbert_abs_err = np.abs(np.asarray(gold_scores) - np.asarray(sbert_preds)).tolist()
    nli_abs_err = np.abs(np.asarray(gold_scores) - np.asarray(nli_det_preds)).tolist()

    results: dict = {
        "dataset": "nkazi/MohlerASAG",
        "split": "open_ended",
        "num_samples": len(gold_scores),
        "offline_elapsed_sec": offline_sec,
        "baselines": {
            "sbert_cosine_only": compute_grading_metrics(gold_scores, sbert_preds, max_score=5.0),
            "nli_plus_deterministic_scorer": compute_grading_metrics(
                gold_scores, nli_det_preds, max_score=5.0
            ),
        },
        "mae_bootstrap_ci_95": {
            "sbert_cosine_only": bootstrap_ci_95(sbert_abs_err),
            "nli_plus_deterministic_scorer": bootstrap_ci_95(nli_abs_err),
        },
        "statistical_comparisons": {
            "nli_vs_sbert_abs_error": {
                "bootstrap_diff": paired_bootstrap_diff_ci(sbert_abs_err, nli_abs_err),
                "wilcoxon": paired_wilcoxon_test(sbert_abs_err, nli_abs_err),
            }
        },
    }

    print(
        f"[SBERT-only] n={len(gold_scores)} | {results['baselines']['sbert_cosine_only']}"
    )
    print(
        f"[NLI + Scorer] n={len(gold_scores)} | {results['baselines']['nli_plus_deterministic_scorer']}"
    )

    llm_cfg = LLMConfig.from_env()
    if run_llm and llm_cfg.provider != "unconfigured":
        evaluator = LLMEvaluator(llm_cfg)
        holistic_preds: list[float] = []
        grounded_preds: list[float] = []
        json_ok = 0

        for row, rubric, cleaned, ev, nli_map in prepared_items:
            holistic_preds.append(
                _holistic_llm_score(
                    evaluator,
                    row["question"],
                    row["instructor_answer"],
                    row["student_answer"],
                    max_marks=5.0,
                )
            )
            evals = evaluator.evaluate_question(cleaned, rubric, ev, nli_map)
            json_ok += 1
            q_score = score_question(
                rubric=rubric,
                evaluations=evals,
                student_id=cleaned.student_id,
                sheet_id=cleaned.sheet_id,
            )
            grounded_preds.append(q_score.awarded_marks)

        results["baselines"]["holistic_direct_llm"] = compute_grading_metrics(
            gold_scores, holistic_preds, max_score=5.0
        )
        results["baselines"]["criterion_grounded_llm_plus_scorer"] = {
            **compute_grading_metrics(gold_scores, grounded_preds, max_score=5.0),
            "json_parse_rate": round(json_ok / max(1, len(prepared_items)), 4),
        }
        holistic_abs_err = np.abs(np.asarray(gold_scores) - np.asarray(holistic_preds)).tolist()
        grounded_abs_err = np.abs(np.asarray(gold_scores) - np.asarray(grounded_preds)).tolist()
        results["mae_bootstrap_ci_95"]["holistic_direct_llm"] = bootstrap_ci_95(holistic_abs_err)
        results["mae_bootstrap_ci_95"]["criterion_grounded_llm_plus_scorer"] = bootstrap_ci_95(
            grounded_abs_err
        )
        results["statistical_comparisons"]["grounded_vs_holistic_abs_error"] = {
            "bootstrap_diff": paired_bootstrap_diff_ci(holistic_abs_err, grounded_abs_err),
            "wilcoxon": paired_wilcoxon_test(holistic_abs_err, grounded_abs_err),
        }
        print(f"[Holistic LLM] {results['baselines']['holistic_direct_llm']}")
        print(
            f"[Criterion-Grounded + Scorer] {results['baselines']['criterion_grounded_llm_plus_scorer']}"
        )
    else:
        results["llm_status"] = (
            "Skipped live LLM baselines (set LLM_PROVIDER/LLM_MODEL/LLM_API_KEY and pass --run-llm to benchmark)."
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "phase4_grading_baselines.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved grading benchmark -> {out_path}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark Phase 4 grading baselines.")
    parser.add_argument("--max-samples", type=int, default=50)
    parser.add_argument("--run-llm", action="store_true")
    args = parser.parse_args()
    evaluate_mohler_grading(max_samples=args.max_samples, run_llm=args.run_llm)


if __name__ == "__main__":
    main()
