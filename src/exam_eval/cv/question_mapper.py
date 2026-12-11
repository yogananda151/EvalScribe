"""Phase 2 (P2.4): Question-wise answer grouping & reconstruction across page breaks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from exam_eval.schemas import CharSpanMapping, RecognizedAnswer, RecognizedLine, ReviewStatus

PAGE_FOOTER_RE = re.compile(
    r"^\s*(?:page\s*)?\d+\s*(?:/|of)\s*(?:total\s*)?\d+\s*$",
    re.IGNORECASE,
)

# Matches: "Q21.", "Q. 21)", "Ans 21:", "26. Distinguish...", "25 list out..."
MARGIN_Q_RE = re.compile(
    r"^\s*(?:Q(?:uestion)?\.?\s*|Ans(?:wer)?\.?\s*)?(\d{1,2})\s*[.):\-]?\s*$",
    re.IGNORECASE,
)
LINE_START_Q_RE = re.compile(
    r"^\s*(?:Q(?:uestion)?\.?\s*|Ans(?:wer)?\.?\s*)?(\d{1,2})\s*(?:([.):])\s+|\s+(?=[A-Za-z]))",
    re.IGNORECASE,
)


@dataclass
class LineWithOptionalMarginText:
    """Line recognition container pairing body text with optional left-margin text."""

    line: RecognizedLine
    margin_text: str = ""


def is_page_footer(text: str) -> bool:
    """Return True if a recognized line is purely a page-number footer (e.g. '1 / total 3')."""
    return bool(PAGE_FOOTER_RE.match(text.strip()))


def detect_question_transition(
    line_text: str,
    margin_text: str = "",
    valid_question_numbers: set[int] | None = None,
) -> tuple[str | None, str]:
    """Detect a question marker from margin/line start and return (question_id, body_text)."""
    if margin_text.strip():
        m = MARGIN_Q_RE.match(margin_text.strip())
        if m:
            q_num = int(m.group(1))
            if valid_question_numbers is None or q_num in valid_question_numbers:
                return f"Q{q_num}", line_text.strip()

    stripped = line_text.strip()
    if not stripped or is_page_footer(stripped):
        return None, stripped

    m_line = LINE_START_Q_RE.match(stripped)
    if m_line:
        q_num = int(m_line.group(1))
        if valid_question_numbers is None or q_num in valid_question_numbers:
            remainder = stripped[m_line.end() :].strip()
            return f"Q{q_num}", remainder

    return None, stripped


def group_lines_by_question(
    lines: Sequence[LineWithOptionalMarginText],
    student_id: str,
    sheet_id: str,
    valid_question_numbers: set[int] | None = None,
    ignore_mcq_numbers: set[int] | None = None,
) -> list[RecognizedAnswer]:
    """State-machine grouping ordered lines into multi-page RecognizedAnswer objects."""
    # Always sort strictly by reading order: (page_number, y1, x1)
    ordered = sorted(
        lines,
        key=lambda item: (item.line.page_number, item.line.bbox.y1, item.line.bbox.x1),
    )

    grouped_lines: dict[str, list[RecognizedLine]] = {}
    question_order: list[str] = []
    active_qid: str | None = None

    for item in ordered:
        text = item.line.text.strip()
        if is_page_footer(text):
            continue

        detected_qid, cleaned_body = detect_question_transition(
            line_text=text,
            margin_text=item.margin_text,
            valid_question_numbers=valid_question_numbers,
        )
        if detected_qid is not None:
            active_qid = detected_qid
            if active_qid not in grouped_lines:
                grouped_lines[active_qid] = []
                question_order.append(active_qid)

        if active_qid is None:
            continue

        if ignore_mcq_numbers is not None:
            q_num = int(active_qid[1:])
            if q_num in ignore_mcq_numbers:
                continue

        body_line = item.line.model_copy(
            update={
                "question_id": active_qid,
                "text": cleaned_body if detected_qid else text,
            }
        )
        if not body_line.text and detected_qid:
            # Skip pure standalone header lines like '21.' that hold no answer words
            continue
        grouped_lines[active_qid].append(body_line)

    answers: list[RecognizedAnswer] = []
    for qid in question_order:
        q_lines = grouped_lines[qid]
        if not q_lines:
            continue

        text_parts: list[str] = []
        char_spans: list[CharSpanMapping] = []
        cursor = 0
        uncertain_words: list[str] = []
        needs_review = False

        for idx, ln in enumerate(q_lines):
            if idx > 0:
                text_parts.append("\n")
                cursor += 1
            start_c = cursor
            text_parts.append(ln.text)
            cursor += len(ln.text)
            char_spans.append(
                CharSpanMapping(
                    start_char=start_c,
                    end_char=cursor,
                    line_id=ln.line_id,
                    page_number=ln.page_number,
                    bbox=ln.bbox,
                )
            )
            if ln.needs_ocr_review:
                needs_review = True
            for wc in ln.word_confidences:
                if wc.is_uncertain:
                    uncertain_words.append(wc.word)
                    needs_review = True

        page_nums = sorted({ln.page_number for ln in q_lines})
        answers.append(
            RecognizedAnswer(
                student_id=student_id,
                sheet_id=sheet_id,
                question_id=qid,
                page_numbers=page_nums,
                lines=q_lines,
                full_text="".join(text_parts),
                char_spans=char_spans,
                uncertain_words=uncertain_words,
                review_status=ReviewStatus.NEEDS_REVIEW if needs_review else ReviewStatus.PENDING,
            )
        )

    return answers
