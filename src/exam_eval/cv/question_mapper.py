"""Phase 2 (P2.4): Question-wise answer grouping & reconstruction across page breaks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from exam_eval.schemas import CharSpanMapping, RecognizedAnswer, RecognizedLine, ReviewStatus

PAGE_FOOTER_RE = re.compile(
    r"^\s*(?:page\s*)?\d+\s*(?:[/|(\\1lI]\s*)?(?:of|total)\s*\d+\s*$",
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
MISREAD_PREFIX_STRIP_RE = re.compile(
    r"^\s*(?:(?:Q(?:uestion)?\.?\s*|Ans(?:wer)?\.?\s*)?\d{1,2}\s*[.):\-]?\s+|[^\s-]{1,4}\s*[.):]\s*|[A-Za-z]{1,3}-(?=[A-Za-z])|[a-z]{1,2}\s+(?=[A-Za-z]))",
    re.IGNORECASE,
)


@dataclass
class LineWithOptionalMarginText:
    """Line recognition container pairing body text with optional margin/prefix text."""

    line: RecognizedLine
    margin_text: str = ""
    prefix_text: str = ""


def is_page_footer(text: str) -> bool:
    """Return True if a recognized line is purely a page-number footer (e.g. '1 / total 3')."""
    return bool(PAGE_FOOTER_RE.match(text.strip()))


def _strip_leading_question_marker(line_text: str) -> str:
    """Remove a leading question number (or OCR-misread marker token) from body text."""
    m_line = LINE_START_Q_RE.match(line_text)
    if m_line:
        return line_text[m_line.end() :].strip()
    m_misread = MISREAD_PREFIX_STRIP_RE.match(line_text)
    if m_misread:
        return line_text[m_misread.end() :].strip()
    return line_text.strip()


def _starts_with_clean_prose_word(line_text: str) -> bool:
    """Return True if line_text begins with a >=3-letter alphabetical word (not a misread Q-No)."""
    no_bullet = re.sub(r'^[\s"\'.\-*]+', "", line_text)
    return bool(re.match(r"^[A-Za-z]{3,}(?:\s|$)", no_bullet))


def detect_question_transition(
    line_text: str,
    margin_text: str = "",
    valid_question_numbers: set[int] | None = None,
    prefix_text: str = "",
    allow_prefix_numbers: set[int] | None = None,
) -> tuple[str | None, str]:
    """Detect a question marker from margin, prefix probe, or line start."""
    if margin_text.strip():
        m = MARGIN_Q_RE.match(margin_text.strip())
        if m:
            q_num = int(m.group(1))
            if valid_question_numbers is None or q_num in valid_question_numbers:
                return f"Q{q_num}", line_text.strip()

    stripped = line_text.strip()
    if not stripped or is_page_footer(stripped):
        return None, stripped

    # Un-squashed leftmost prefix crop is more reliable for leading digits than full-line OCR,
    # unless full-line OCR already started cleanly with a >=3-letter prose word (e.g. "- This model").
    if prefix_text.strip() and not _starts_with_clean_prose_word(stripped):
        m_pref = LINE_START_Q_RE.match(prefix_text.strip()) or MARGIN_Q_RE.match(prefix_text.strip())
        if m_pref:
            q_num = int(m_pref.group(1))
            valid_for_prefix = (
                (valid_question_numbers is None or q_num in valid_question_numbers)
                and (allow_prefix_numbers is None or q_num in allow_prefix_numbers)
            )
            if valid_for_prefix:
                pref_tail = re.sub(r"[^A-Za-z]", "", prefix_text.strip()[m_pref.end() :])
                if len(pref_tail) >= 3 and stripped.lower().startswith(pref_tail[:3].lower()):
                    return f"Q{q_num}", stripped
                return f"Q{q_num}", _strip_leading_question_marker(stripped)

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

        # Once inside subjective questions, do not let noisy prefix probes jump back to ignored MCQs
        allow_prefix = None
        if ignore_mcq_numbers and active_qid is not None and int(active_qid[1:]) not in ignore_mcq_numbers:
            if valid_question_numbers is not None:
                allow_prefix = valid_question_numbers - ignore_mcq_numbers
            else:
                allow_prefix = set(range(1, 100)) - ignore_mcq_numbers

        detected_qid, cleaned_body = detect_question_transition(
            line_text=text,
            margin_text=item.margin_text,
            valid_question_numbers=valid_question_numbers,
            prefix_text=item.prefix_text,
            allow_prefix_numbers=allow_prefix,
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
