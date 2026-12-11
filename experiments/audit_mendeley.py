"""Phase 1 (P1.2): Audit the Mendeley Exam Dataset (PDFs, Questions, Answer Key, Marks CSV).

Separates Part I MCQs (Q1-Q20) from Part II Short Answers (Q21-Q35), inspects all
50 Student_Pdf files via PyMuPDF, flags CSV anomalies (NC, NM, blanks, >max_marks),
and builds clean interim manifests plus a student-disjoint train/val/test split.
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from pathlib import Path

import pymupdf

from exam_eval.schemas import ExamRubric, QuestionRubric, RubricCriterion

MENDELEY_ROOT = Path("data/raw/mendeley")
INTERIM_DIR = Path("data/interim")
PROCESSED_DIR = Path("data/processed")

SHORT_ANSWER_QIDS = [str(i) for i in range(21, 36)]
MCQ_QIDS = [str(i) for i in range(1, 21)]


def parse_short_answer_questions(question_txt_path: Path) -> dict[str, str]:
    """Extract Q21-Q35 prompt strings from Question.txt."""
    lines = question_txt_path.read_text(encoding="utf-8", errors="replace").splitlines()
    questions: dict[str, str] = {}
    in_part_ii = False
    for raw_line in lines:
        line = raw_line.strip()
        if line.startswith("Part II:"):
            in_part_ii = True
            continue
        if not in_part_ii or not line:
            continue
        match = re.match(r"^(\d+)\.\s*(.+)$", line)
        if match:
            qid, text = match.group(1), match.group(2).strip()
            questions[qid] = text
    return questions


def parse_answer_key(answerkey_path: Path) -> dict[str, dict[str, str]]:
    """Parse answerkey.txt CSV into question_number -> {type, correct_answer}."""
    records: dict[str, dict[str, str]] = {}
    with answerkey_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            qnum = row["Question_Number"].strip()
            records[qnum] = {
                "type": row["Type"].strip(),
                "correct_answer": row["Correct_Answer"].strip(),
            }
    return records


def audit_pdfs(pdf_dir: Path, expected_students: list[str]) -> dict:
    """Check readability, page count, dimensions, and embedded text presence across PDFs."""
    report = {
        "total_expected": len(expected_students),
        "readable_count": 0,
        "missing_pdfs": [],
        "corrupt_pdfs": [],
        "page_count_distribution": Counter(),
        "pdfs_with_embedded_text": 0,
        "per_student": {},
    }
    for sid in expected_students:
        pdf_path = pdf_dir / f"{sid}.pdf"
        if not pdf_path.exists():
            report["missing_pdfs"].append(sid)
            continue
        try:
            with pymupdf.open(pdf_path) as doc:
                num_pages = len(doc)
                page_sizes = []
                has_text = False
                for page in doc:
                    rect = page.rect
                    page_sizes.append([round(rect.width, 1), round(rect.height, 1)])
                    if page.get_text("text").strip():
                        has_text = True
                report["readable_count"] += 1
                report["page_count_distribution"][str(num_pages)] += 1
                if has_text:
                    report["pdfs_with_embedded_text"] += 1
                report["per_student"][sid] = {
                    "pdf_path": str(pdf_path).replace("\\", "/"),
                    "num_pages": num_pages,
                    "page_sizes_pt": page_sizes,
                    "has_embedded_text": has_text,
                }
        except Exception as exc:  # pragma: no cover - defensive file check
            report["corrupt_pdfs"].append({"student_id": sid, "error": str(exc)})

    report["page_count_distribution"] = dict(report["page_count_distribution"])
    return report


def audit_marks_csv(marks_csv_path: Path) -> tuple[list[dict], dict]:
    """Parse Teacher_manual_marks_Anonymized.csv and inspect Q21-Q35 anomalies."""
    students_records: list[dict] = []
    anomalies: list[dict] = []
    status_counts = Counter()

    with marks_csv_path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sid = row["Student_ID"].strip()
            short_scores: dict[str, float | None] = {}
            short_raw_status: dict[str, str] = {}

            for qid in SHORT_ANSWER_QIDS:
                raw_val = (row.get(qid) or "").strip()
                if raw_val == "":
                    short_scores[qid] = None
                    short_raw_status[qid] = "blank"
                    status_counts["blank"] += 1
                elif raw_val.upper() in {"NC", "NM"}:
                    short_scores[qid] = None
                    short_raw_status[qid] = raw_val.upper()
                    status_counts[raw_val.upper()] += 1
                    anomalies.append({"student_id": sid, "question_id": qid, "issue": f"non_numeric_{raw_val.upper()}"})
                else:
                    try:
                        val = float(raw_val)
                        short_scores[qid] = val
                        short_raw_status[qid] = "scored"
                        status_counts["scored"] += 1
                        if val < 0.0 or val > 2.0:
                            anomalies.append(
                                {
                                    "student_id": sid,
                                    "question_id": qid,
                                    "issue": "score_out_of_2mark_bounds",
                                    "value": val,
                                }
                            )
                    except ValueError:
                        short_scores[qid] = None
                        short_raw_status[qid] = f"unparsed:{raw_val}"
                        status_counts["unparsed"] += 1
                        anomalies.append({"student_id": sid, "question_id": qid, "issue": f"unparsed:{raw_val}"})

            computed_short_sum = sum(v for v in short_scores.values() if v is not None)
            recorded_short_sum = float(row["2 marks"]) if row["2 marks"].strip() else 0.0
            if abs(computed_short_sum - recorded_short_sum) > 1e-6:
                anomalies.append(
                    {
                        "student_id": sid,
                        "question_id": "ALL_SHORT",
                        "issue": "sum_mismatch",
                        "computed": computed_short_sum,
                        "recorded": recorded_short_sum,
                    }
                )

            students_records.append(
                {
                    "student_id": sid,
                    "mcq_mark": float(row["MCQ mark"]) if row["MCQ mark"].strip() else None,
                    "short_answer_total_recorded": recorded_short_sum,
                    "short_answer_total_computed": computed_short_sum,
                    "total_recorded": float(row["total"]) if row["total"].strip() else None,
                    "short_scores": short_scores,
                    "short_raw_status": short_raw_status,
                }
            )

    summary = {
        "total_students": len(students_records),
        "short_answer_cell_counts": dict(status_counts),
        "anomalies": anomalies,
    }
    return students_records, summary


def build_draft_rubric(questions: dict[str, str], answer_key: dict[str, dict[str, str]]) -> ExamRubric:
    """Create a schema-valid draft ExamRubric for Mendeley Part II (Q21-Q35, 30 marks)."""
    q_rubrics: list[QuestionRubric] = []
    for qid in SHORT_ANSWER_QIDS:
        q_text = questions[qid]
        ref_ans = answer_key[qid]["correct_answer"]
        # Initial 2-criterion equal split (1.0 + 1.0 = 2.0) ready for faculty refinement
        q_rubrics.append(
            QuestionRubric(
                question_id=f"Q{qid}",
                question_text=q_text,
                reference_answer=ref_ans,
                max_marks=2.0,
                criteria=[
                    RubricCriterion(
                        criterion_id=f"Q{qid}_C1",
                        description=f"Core concept definition/explanation: {ref_ans}",
                        max_marks=2.0,
                        keywords=[],
                        partial_credit_allowed=True,
                        partial_credit_ratio=0.5,
                    )
                ],
            )
        )
    return ExamRubric(
        exam_id="mendeley_ds_part2",
        title="Mendeley Data Science Short Answers (Q21-Q35)",
        questions=q_rubrics,
        total_marks=30.0,
    )


def create_student_splits(student_ids: list[str], seed: int = 42) -> dict[str, list[str]]:
    """Create deterministic writer-disjoint 70/15/15 splits across students."""
    shuffled = list(student_ids)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_train = int(round(0.70 * n))
    n_val = int(round(0.15 * n))
    train_ids = sorted(shuffled[:n_train], key=lambda s: int(s.split("_")[1]))
    val_ids = sorted(shuffled[n_train : n_train + n_val], key=lambda s: int(s.split("_")[1]))
    test_ids = sorted(shuffled[n_train + n_val :], key=lambda s: int(s.split("_")[1]))
    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(val_ids).isdisjoint(test_ids)
    return {"train": train_ids, "val": val_ids, "test": test_ids}


def main() -> None:
    INTERIM_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    questions = parse_short_answer_questions(MENDELEY_ROOT / "Question.txt")
    answer_key = parse_answer_key(MENDELEY_ROOT / "answerkey.txt")
    students_records, csv_summary = audit_marks_csv(
        MENDELEY_ROOT / "Teacher_manual_marks_Anonymized.csv"
    )
    student_ids = [rec["student_id"] for rec in students_records]
    pdf_report = audit_pdfs(MENDELEY_ROOT / "Student_Pdf", student_ids)
    draft_rubric = build_draft_rubric(questions, answer_key)
    splits = create_student_splits(student_ids)

    manifest = {
        "dataset": "mendeley_sf3kvjwknt_v1",
        "excluded_mcqs": MCQ_QIDS,
        "included_short_answers": SHORT_ANSWER_QIDS,
        "csv_summary": csv_summary,
        "pdf_summary": {
            k: v for k, v in pdf_report.items() if k != "per_student"
        },
        "splits": splits,
        "students": [
            {
                **rec,
                "pdf": pdf_report["per_student"].get(rec["student_id"]),
            }
            for rec in students_records
        ],
    }

    (INTERIM_DIR / "mendeley_audit_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    (PROCESSED_DIR / "mendeley_short_answer_rubric.json").write_text(
        draft_rubric.model_dump_json(indent=2), encoding="utf-8"
    )

    print("=== MENDELEY DATASET AUDIT COMPLETE ===")
    print(f"Students audited       : {csv_summary['total_students']}")
    print(f"Readable Student PDFs  : {pdf_report['readable_count']} / {pdf_report['total_expected']}")
    print(f"Page count distribution: {pdf_report['page_count_distribution']}")
    print(f"PDFs w/ embedded text  : {pdf_report['pdfs_with_embedded_text']}")
    print(f"Short-answer cell stats: {csv_summary['short_answer_cell_counts']}")
    print(f"CSV anomalies detected : {len(csv_summary['anomalies'])}")
    for anom in csv_summary["anomalies"]:
        print(f"  - {anom}")
    print(
        f"Writer-disjoint splits : train={len(splits['train'])}, "
        f"val={len(splits['val'])}, test={len(splits['test'])}"
    )
    print(f"Saved manifest         : {INTERIM_DIR / 'mendeley_audit_manifest.json'}")
    print(f"Saved draft rubric     : {PROCESSED_DIR / 'mendeley_short_answer_rubric.json'}")


if __name__ == "__main__":
    main()
