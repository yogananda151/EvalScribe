"""Phase 3 (P3.1): Domain-safe OCR text normalization & line-aware sentence splitting."""

from __future__ import annotations

import re
from dataclasses import dataclass

from exam_eval.schemas import BoundingBox, RecognizedAnswer, ReviewStatus

# Abbreviations / alphanumeric codes immediately preceding a period
NON_SPLITTING_PERIOD_RE = re.compile(
    r"(?:\b(?:e\.g|i\.e|etc|vs|Dr|Prof|Fig|Eq|No|Ans|approx)|[A-Z]\.[A-Z])$",
    re.IGNORECASE,
)


@dataclass
class CleanedSentence:
    """Normalized sentence traced back to its original scanned line coordinates."""

    sentence_index: int
    text: str
    line_id: str
    page_number: int
    bbox: BoundingBox
    contributing_line_ids: list[str]


@dataclass
class CleanedAnswer:
    """Cleaned student answer text and line-mapped sentences ready for retrieval & NLI."""

    student_id: str
    sheet_id: str
    question_id: str
    clean_full_text: str
    sentences: list[CleanedSentence]
    uncertain_words: list[str]


def clean_ocr_fragment(text: str) -> str:
    """Normalize spurious OCR artifacts while preserving technical terms and hyphenated tokens."""
    cleaned = text.strip()
    if not cleaned:
        return ""

    # Remove stray OCR quote artifacts around spaces/punctuation without touching "doesn't"
    cleaned = re.sub(r'(?<!\w)["“”]+|["“”]+(?!\w)', " ", cleaned)
    cleaned = re.sub(r"(?<!\w)'+|'+(?!\w)", " ", cleaned)

    # Collapse whitespace before punctuation: "data ." -> "data."
    cleaned = re.sub(r"\s+([.,;:?!])", r"\1", cleaned)
    # Ensure space after comma/colon/semicolon when followed by letters (not numbers like 1,500)
    cleaned = re.sub(r"([,;:])(?=[A-Za-z])", r"\1 ", cleaned)
    # Normalize multiple spaces
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def split_sentences_preserving_abbreviations(text: str) -> list[str]:
    """Split normalized text into sentences without breaking technical codes like K.NN or e.g."""
    if not text.strip():
        return []

    sentences: list[str] = []
    paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]

    for para in paragraphs:
        start = 0
        i = 0
        n = len(para)
        while i < n:
            ch = para[i]
            if ch in ".!?":
                next_is_boundary = (i + 1 == n) or (
                    i + 1 < n and para[i + 1].isspace()
                )
                before_punct = para[start:i]
                # Avoid splitting on decimals (1.5), codes (M.1, P.1, K.NN), or abbreviations (e.g.)
                is_decimal = ch == "." and i > 0 and i + 1 < n and para[i - 1].isdigit() and para[i + 1].isdigit()
                is_abbrev = ch == "." and bool(NON_SPLITTING_PERIOD_RE.search(before_punct))
                if next_is_boundary and not is_decimal and not is_abbrev:
                    seg = para[start : i + 1].strip()
                    if seg:
                        sentences.append(seg)
                    start = i + 1
                    while start < n and para[start].isspace():
                        start += 1
                    i = start
                    continue
            i += 1

        tail = para[start:].strip()
        if tail:
            sentences.append(tail)

    return sentences


def clean_recognized_answer(answer: RecognizedAnswer) -> CleanedAnswer:
    """Clean OCR text and trace every sentence back to its source image line coordinates."""
    if not answer.lines:
        clean_text = clean_ocr_fragment(answer.full_text)
        raw_sents = split_sentences_preserving_abbreviations(clean_text)
        default_bbox = BoundingBox(x1=0, y1=0, x2=1, y2=1)
        default_page = answer.page_numbers[0] if answer.page_numbers else 1
        sentences = [
            CleanedSentence(
                sentence_index=idx,
                text=sent,
                line_id=f"{answer.sheet_id}_{answer.question_id}_text",
                page_number=default_page,
                bbox=default_bbox,
                contributing_line_ids=[f"{answer.sheet_id}_{answer.question_id}_text"],
            )
            for idx, sent in enumerate(raw_sents)
        ]
        return CleanedAnswer(
            student_id=answer.student_id,
            sheet_id=answer.sheet_id,
            question_id=answer.question_id,
            clean_full_text=" ".join(raw_sents) if raw_sents else clean_text,
            sentences=sentences,
            uncertain_words=list(answer.uncertain_words),
        )

    # Reconstruct clean prose across lines, joining soft line-wrap hyphens when lowercase continues
    stitched_segments: list[tuple[str, int]] = []  # (cleaned_text, line_idx)
    line_char_ranges: list[tuple[int, int, int]] = []  # (start_char, end_char, line_idx)
    cursor = 0

    for idx, line in enumerate(answer.lines):
        frag = clean_ocr_fragment(line.text)
        if not frag:
            continue

        if stitched_segments and stitched_segments[-1][0].endswith("-") and frag[0].islower():
            # Join wrapped word: "pre-\nprocessing" -> "preprocessing"
            prev_text, prev_idx = stitched_segments[-1]
            stitched_segments[-1] = (prev_text[:-1], prev_idx)
            # Recompute range end for previous entry
            p_start, p_end, _ = line_char_ranges[-1]
            line_char_ranges[-1] = (p_start, max(p_start, p_end - 1), prev_idx)
            cursor = max(0, cursor - 1)
        elif stitched_segments:
            stitched_segments.append((" ", -1))
            cursor += 1

        start_c = cursor
        stitched_segments.append((frag, idx))
        cursor += len(frag)
        line_char_ranges.append((start_c, cursor, idx))

    clean_full = "".join(part for part, _ in stitched_segments).strip()
    raw_sents = split_sentences_preserving_abbreviations(clean_full)

    sentences: list[CleanedSentence] = []
    search_pos = 0
    for s_idx, sent in enumerate(raw_sents):
        found_at = clean_full.find(sent, search_pos)
        if found_at == -1:
            found_at = search_pos
        sent_end = found_at + len(sent)
        search_pos = sent_end

        overlapping_indices = [
            l_idx
            for l_start, l_end, l_idx in line_char_ranges
            if l_end > found_at and l_start < sent_end
        ]
        if not overlapping_indices:
            overlapping_indices = [0]

        primary_line = answer.lines[overlapping_indices[0]]
        sentences.append(
            CleanedSentence(
                sentence_index=s_idx,
                text=sent,
                line_id=primary_line.line_id,
                page_number=primary_line.page_number,
                bbox=primary_line.bbox,
                contributing_line_ids=[answer.lines[i].line_id for i in overlapping_indices],
            )
        )

    return CleanedAnswer(
        student_id=answer.student_id,
        sheet_id=answer.sheet_id,
        question_id=answer.question_id,
        clean_full_text=clean_full,
        sentences=sentences,
        uncertain_words=list(answer.uncertain_words),
    )


def wrap_clean_text_as_recognized_answer(
    question_id: str,
    student_id: str,
    text: str,
    sheet_id: str = "clean_text",
) -> RecognizedAnswer:
    """Wrap a typed dataset answer string into a RecognizedAnswer schema for uniform NLP input."""
    return RecognizedAnswer(
        student_id=student_id,
        sheet_id=sheet_id,
        question_id=question_id,
        page_numbers=[1],
        lines=[],
        full_text=text,
        char_spans=[],
        uncertain_words=[],
        review_status=ReviewStatus.PENDING,
    )
