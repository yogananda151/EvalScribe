"""Phase 5 (P5.4): Cross-stage verification gate (OCR uncertainty + NLI/LLM + borderline).

Combines Computer Vision token/line uncertainty signals with NLP evidence retrieval,
NLI verification, and evaluator decisions to produce human-readable faculty review flags
and safe routing decisions without altering deterministic arithmetic scoring rules.
"""

from __future__ import annotations

import difflib
import re
from dataclasses import dataclass, field
from typing import Sequence

from exam_eval.nlp.llm_evaluator import detect_nli_llm_conflict
from exam_eval.schemas import (
    CriterionEvaluation,
    CriterionSupportStatus,
    QuestionRubric,
    QuestionScore,
    RecognizedAnswer,
    RecognizedLine,
    ReviewStatus,
    RubricCriterion,
)
from .rubric_engine import score_question

STOPWORDS = {
    "the", "and", "for", "with", "that", "this", "from", "into", "are", "was",
    "were", "have", "has", "been", "being", "which", "where", "when", "what",
    "explain", "define", "describe", "concept", "student", "answer", "using",
}


@dataclass
class VerificationGateConfig:
    """Configuration flags and thresholds matching configs/nlp_config.yaml."""

    flag_ocr_uncertainty_on_keywords: bool = True
    flag_nli_llm_disagreement: bool = True
    flag_borderline_partial_credit: bool = True
    raw_word_uncertainty_threshold: float = 0.70
    calibrated_error_prob_threshold: float = 0.30
    use_calibrated_threshold_only: bool = False
    keyword_fuzzy_similarity_threshold: float = 0.68
    abut_word_window: int = 2
    borderline_entail_low_band: tuple[float, float] = (0.28, 0.42)
    borderline_entail_high_band: tuple[float, float] = (0.62, 0.76)
    min_evidence_similarity: float = 0.32


@dataclass
class VerificationGateDecision:
    """Aggregated cross-stage review decision with human-readable audit reasons."""

    question_id: str
    needs_review: bool
    review_status: ReviewStatus
    review_reasons: list[str] = field(default_factory=list)
    flagged_line_ids: list[str] = field(default_factory=list)
    flagged_criteria_ids: list[str] = field(default_factory=list)
    ocr_trigger_count: int = 0
    conflict_trigger_count: int = 0
    borderline_trigger_count: int = 0


def _alpha_words(text: str, min_len: int = 3) -> list[str]:
    return [
        w
        for w in re.findall(r"[a-z]+", text.lower())
        if len(w) >= min_len and w not in STOPWORDS
    ]


def _extract_criterion_concept_terms(criterion: RubricCriterion) -> list[str]:
    terms: list[str] = []
    seen: set[str] = set()
    for src in list(criterion.keywords) + [criterion.description]:
        for tok in _alpha_words(src, min_len=4):
            if tok not in seen:
                seen.add(tok)
                terms.append(tok)
    return terms


def _fuzzy_keyword_match(token: str, keywords: Sequence[str], threshold: float) -> str | None:
    if len(token) < 3 or not keywords:
        return None
    best_kw: str | None = None
    best_ratio = 0.0
    for kw in keywords:
        if token == kw:
            return kw
        ratio = difflib.SequenceMatcher(None, token, kw).ratio()
        if ratio >= threshold and ratio > best_ratio:
            best_ratio = ratio
            best_kw = kw
    return best_kw


def _find_line_ocr_risks(
    criterion: RubricCriterion,
    evaluation: CriterionEvaluation,
    lines: Sequence[RecognizedLine],
    config: VerificationGateConfig,
) -> list[tuple[str, str]]:
    """Return list of (line_id, reason) pairs when uncertain OCR touches criterion evidence."""
    findings: list[tuple[str, str]] = []
    concept_terms = _extract_criterion_concept_terms(criterion)
    concept_set = set(concept_terms)
    quote_tokens = set(_alpha_words(evaluation.evidence_quote, min_len=3))
    evidence_line_ids = {m.line_id for m in evaluation.evidence_matches}
    evidence_tokens = {
        tok
        for m in evaluation.evidence_matches
        for tok in _alpha_words(m.sentence_text, min_len=3)
    }

    for ln in lines:
        ln_tokens_ordered = re.findall(r"[A-Za-z0-9']+", ln.text.lower())
        kw_positions = [
            idx for idx, w in enumerate(ln_tokens_ordered) if re.sub(r"[^a-z]", "", w) in concept_set
        ]

        line_flagged = False
        for w_idx, wc in enumerate(ln.word_confidences):
            clean_tok = re.sub(r"[^a-z]", "", wc.word.lower())
            if len(clean_tok) < 3:
                continue

            if wc.calibrated_error_prob is not None:
                if config.use_calibrated_threshold_only:
                    is_unc = wc.calibrated_error_prob >= config.calibrated_error_prob_threshold
                else:
                    is_unc = bool(
                        wc.calibrated_error_prob >= config.calibrated_error_prob_threshold
                        or wc.raw_prob < config.raw_word_uncertainty_threshold
                    )
            else:
                is_unc = bool(
                    wc.is_uncertain or wc.raw_prob < config.raw_word_uncertainty_threshold
                )
            if not is_unc:
                continue

            fuzzy_kw = _fuzzy_keyword_match(
                clean_tok, concept_terms, config.keyword_fuzzy_similarity_threshold
            )
            in_quote_or_ev = clean_tok in quote_tokens or (
                ln.line_id in evidence_line_ids and clean_tok in evidence_tokens
            )

            # Check positional adjacency if line tokens align nearby rubric keywords
            abuts_kw = False
            if kw_positions:
                approx_pos = min(w_idx, len(ln_tokens_ordered) - 1)
                abuts_kw = any(abs(approx_pos - kp) <= config.abut_word_window for kp in kw_positions)

            if fuzzy_kw is not None or in_quote_or_ev or abuts_kw:
                conf_detail = f"p={wc.raw_prob:.2f}"
                if wc.calibrated_error_prob is not None:
                    conf_detail += f", cal_err={wc.calibrated_error_prob:.2f}"
                if fuzzy_kw is not None and fuzzy_kw != clean_tok:
                    near_str = f' (near keyword "{fuzzy_kw}")'
                elif fuzzy_kw is not None:
                    near_str = " (rubric keyword)"
                elif abuts_kw:
                    near_str = " (adjacent to rubric keyword)"
                else:
                    near_str = " (in evidence quote)"

                reason = (
                    f'Low OCR conf ({conf_detail}) on "{wc.word}"{near_str} '
                    f"in {ln.line_id} (p.{ln.page_number}) for {criterion.criterion_id}"
                )
                findings.append((ln.line_id, reason))
                line_flagged = True

        # Catch omitted-word line warnings on retrieved evidence lines even without single-word hits
        if not line_flagged and ln.omission_suspected and ln.line_id in evidence_line_ids:
            findings.append(
                (
                    ln.line_id,
                    f"Line {ln.line_id} (p.{ln.page_number}) flagged for possible OCR omission near {criterion.criterion_id} evidence",
                )
            )

    return findings


def evaluate_verification_gate(
    rubric: QuestionRubric,
    evaluations: Sequence[CriterionEvaluation],
    recognized_answer: RecognizedAnswer | None = None,
    config: VerificationGateConfig | None = None,
) -> tuple[list[CriterionEvaluation], VerificationGateDecision]:
    """Run all cross-stage review checks and return enriched CriterionEvaluations + GateDecision."""
    cfg = config or VerificationGateConfig()
    eval_by_id = {ev.criterion_id: ev for ev in evaluations}
    lines = recognized_answer.lines if recognized_answer is not None else []
    non_blank_answer = bool(
        recognized_answer is not None and recognized_answer.full_text.strip()
    )

    enriched: list[CriterionEvaluation] = []
    reasons: list[str] = []
    flagged_lines: list[str] = []
    flagged_criteria: list[str] = []
    ocr_count = 0
    conflict_count = 0
    borderline_count = 0

    for crit in rubric.criteria:
        cid = crit.criterion_id
        ev = eval_by_id.get(cid)
        if ev is None:
            continue

        crit_flagged = False
        has_ocr_overlap = ev.ocr_uncertainty_overlap

        # 1. OCR uncertainty overlapping / abutting rubric keywords or retrieved evidence
        if cfg.flag_ocr_uncertainty_on_keywords:
            if lines:
                line_hits = _find_line_ocr_risks(crit, ev, lines, cfg)
                for lid, msg in line_hits:
                    has_ocr_overlap = True
                    crit_flagged = True
                    ocr_count += 1
                    if lid not in flagged_lines:
                        flagged_lines.append(lid)
                    if msg not in reasons:
                        reasons.append(msg)
            elif recognized_answer is not None and recognized_answer.uncertain_words:
                # Line-less fallback check (e.g., unit/synthetic answers with top-level uncertain_words)
                concept_terms = _extract_criterion_concept_terms(crit)
                for uw in recognized_answer.uncertain_words:
                    clean_tok = re.sub(r"[^a-z]", "", uw.lower())
                    if len(clean_tok) < 3:
                        continue
                    fuzzy_kw = _fuzzy_keyword_match(
                        clean_tok, concept_terms, cfg.keyword_fuzzy_similarity_threshold
                    )
                    if fuzzy_kw is not None or clean_tok in set(_alpha_words(ev.evidence_quote)):
                        has_ocr_overlap = True
                        crit_flagged = True
                        ocr_count += 1
                        msg = f'Uncertain OCR token "{uw}" affects {cid} evidence'
                        if msg not in reasons:
                            reasons.append(msg)

            if ev.ocr_uncertainty_overlap and not any(cid in r and "OCR" in r for r in reasons):
                crit_flagged = True
                ocr_count += 1
                reasons.append(f"Uncertain OCR text overlaps criterion {cid}")

        # 2. NLI vs. Evaluator disagreement
        has_conflict = ev.nli_llm_conflict or detect_nli_llm_conflict(ev.nli_result, ev.status)
        if cfg.flag_nli_llm_disagreement and has_conflict:
            crit_flagged = True
            conflict_count += 1
            if ev.nli_result is not None:
                msg = (
                    f"NLI ({ev.nli_result.predicted_status.value}, "
                    f"entail={ev.nli_result.entailment_prob:.2f}) disagrees with "
                    f"evaluator ({ev.status.value}) on {cid}"
                )
            else:
                msg = f"NLI and evaluator disagree on {cid}"
            if msg not in reasons:
                reasons.append(msg)

        # 3. Borderline partial credit / narrow NLI threshold margin / weak retrieval support
        if cfg.flag_borderline_partial_credit:
            borderline_msg: str | None = None
            if ev.status == CriterionSupportStatus.PARTIALLY_SUPPORTED:
                borderline_msg = f"Borderline partial-credit evaluation on {cid}"
            elif ev.nli_result is not None:
                ep = ev.nli_result.entailment_prob
                lo1, hi1 = cfg.borderline_entail_low_band
                lo2, hi2 = cfg.borderline_entail_high_band
                if lo1 <= ep <= hi1 or lo2 <= ep <= hi2:
                    borderline_msg = (
                        f"Borderline NLI entailment ({ep:.2f}) near decision threshold on {cid}"
                    )
            if borderline_msg is None and non_blank_answer and ev.status != CriterionSupportStatus.NOT_ESTABLISHED:
                max_sim = max((m.similarity_score for m in ev.evidence_matches), default=0.0)
                if evaluation_needs_evidence_check(ev) and max_sim < cfg.min_evidence_similarity:
                    borderline_msg = (
                        f"Weak semantic retrieval similarity ({max_sim:.2f}) for credited criterion {cid}"
                    )

            if borderline_msg is not None:
                crit_flagged = True
                borderline_count += 1
                if borderline_msg not in reasons:
                    reasons.append(borderline_msg)

        if crit_flagged and cid not in flagged_criteria:
            flagged_criteria.append(cid)

        enriched.append(
            ev.model_copy(
                update={
                    "ocr_uncertainty_overlap": has_ocr_overlap,
                    "nli_llm_conflict": has_conflict,
                }
            )
        )

    # Preserve any missing-criterion evaluations handled later by score_question
    missing_cids = [c.criterion_id for c in rubric.criteria if c.criterion_id not in eval_by_id]
    for mcid in missing_cids:
        flagged_criteria.append(mcid)
        reasons.append(f"Missing criterion evaluation for {mcid}")

    needs_review = bool(reasons) or (
        not cfg.use_calibrated_threshold_only
        and recognized_answer is not None
        and recognized_answer.review_status == ReviewStatus.NEEDS_REVIEW
        and bool(recognized_answer.uncertain_words)
    )
    if needs_review and not reasons and recognized_answer is not None:
        reasons.append(
            f"Answer flagged for OCR review ({', '.join(recognized_answer.uncertain_words[:5])})"
        )

    decision = VerificationGateDecision(
        question_id=rubric.question_id,
        needs_review=needs_review,
        review_status=ReviewStatus.NEEDS_REVIEW if needs_review else ReviewStatus.AUTO_APPROVED,
        review_reasons=reasons,
        flagged_line_ids=flagged_lines,
        flagged_criteria_ids=flagged_criteria,
        ocr_trigger_count=ocr_count,
        conflict_trigger_count=conflict_count,
        borderline_trigger_count=borderline_count,
    )
    return enriched, decision


def evaluation_needs_evidence_check(ev: CriterionEvaluation) -> bool:
    """Return True if an evaluation awards credit while evidence similarity may be thin."""
    return bool(ev.evidence_matches) and ev.status in {
        CriterionSupportStatus.SUPPORTED,
        CriterionSupportStatus.PARTIALLY_SUPPORTED,
    }


def score_question_with_gate(
    rubric: QuestionRubric,
    evaluations: Sequence[CriterionEvaluation],
    student_id: str,
    sheet_id: str,
    recognized_answer: RecognizedAnswer | None = None,
    gate_config: VerificationGateConfig | None = None,
    rounding_increment: float | None = None,
) -> tuple[QuestionScore, VerificationGateDecision]:
    """Run cross-stage verification gate and deterministic rubric scoring together."""
    enriched_evals, gate_decision = evaluate_verification_gate(
        rubric=rubric,
        evaluations=evaluations,
        recognized_answer=recognized_answer,
        config=gate_config,
    )
    q_score = score_question(
        rubric=rubric,
        evaluations=enriched_evals,
        student_id=student_id,
        sheet_id=sheet_id,
        recognized_answer=recognized_answer,
        rounding_increment=rounding_increment,
    )

    # Merge human-readable gate reasons cleanly without duplicates
    merged_reasons: list[str] = list(gate_decision.review_reasons)
    for r in q_score.review_reasons:
        if r not in merged_reasons and not any(
            prefix in r for prefix in ("Uncertain OCR text overlaps", "NLI and LLM disagree")
        ):
            merged_reasons.append(r)

    final_status = (
        ReviewStatus.NEEDS_REVIEW
        if (gate_decision.needs_review or merged_reasons)
        else ReviewStatus.AUTO_APPROVED
    )
    updated_score = q_score.model_copy(
        update={
            "review_status": final_status,
            "review_reasons": merged_reasons,
        }
    )
    return updated_score, gate_decision
