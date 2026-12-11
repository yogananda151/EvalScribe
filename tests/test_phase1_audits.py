"""Unit tests for Phase 1 dataset audit utilities."""

from pathlib import Path

from audit_mendeley import (
    audit_marks_csv,
    build_draft_rubric,
    create_student_splits,
    parse_answer_key,
    parse_short_answer_questions,
)
from audit_smhd import clean_smhd_line


def test_student_splits_are_disjoint_and_complete() -> None:
    ids = [f"Student_{i}" for i in range(1, 51)]
    splits = create_student_splits(ids, seed=42)
    train, val, test = set(splits["train"]), set(splits["val"]), set(splits["test"])
    assert len(train) + len(val) + len(test) == 50
    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)


def test_smhd_strikeout_cleaning() -> None:
    clean_text, has_strike = clean_smhd_line("they are non # entities having")
    assert has_strike is True
    assert clean_text == "they are non entities having"

    plain_text, has_strike_2 = clean_smhd_line("Protein in nature")
    assert has_strike_2 is False
    assert plain_text == "Protein in nature"


def test_mendeley_files_audit_if_present() -> None:
    root = Path("data/raw/mendeley")
    if not (root / "Question.txt").exists():
        return
    questions = parse_short_answer_questions(root / "Question.txt")
    answer_key = parse_answer_key(root / "answerkey.txt")
    assert len(questions) == 15
    assert "21" in questions and "35" in questions

    rubric = build_draft_rubric(questions, answer_key)
    assert rubric.total_marks == 30.0
    assert len(rubric.questions) == 15

    records, summary = audit_marks_csv(root / "Teacher_manual_marks_Anonymized.csv")
    assert summary["total_students"] == 50
    assert len(records) == 50
    assert any(a["issue"] == "score_out_of_2mark_bounds" for a in summary["anomalies"])
