"""Phase 3 (P3.3): DeBERTa NLI Cross-Encoder verifying student concepts against criteria."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from exam_eval.schemas import CriterionSupportStatus, EvidenceMatch, NLIResult, QuestionRubric
from .cleaner import CleanedAnswer
from .retriever import build_context_window


@dataclass
class NLIConfig:
    """Configuration for Cross-Encoder NLI verification and 4-way status mapping."""

    model_id: str = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
    context_window_sentences: int = 2
    supported_entailment_threshold: float = 0.70
    partial_entailment_threshold: float = 0.35
    contradiction_threshold: float = 0.50
    batch_size: int = 8
    max_length: int = 512
    device: str = "auto"


def map_nli_probs_to_status(
    entailment_prob: float,
    neutral_prob: float,
    contradiction_prob: float,
    config: NLIConfig | None = None,
) -> CriterionSupportStatus:
    """Map 3-way NLI simplex probabilities into 4-way rubric CriterionSupportStatus."""
    cfg = config or NLIConfig()
    if contradiction_prob >= cfg.contradiction_threshold and contradiction_prob > entailment_prob:
        return CriterionSupportStatus.CONTRADICTED
    if entailment_prob >= cfg.supported_entailment_threshold:
        return CriterionSupportStatus.SUPPORTED
    if entailment_prob >= cfg.partial_entailment_threshold:
        return CriterionSupportStatus.PARTIALLY_SUPPORTED
    return CriterionSupportStatus.NOT_ESTABLISHED


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=-1, keepdims=True)


FOUR_WAY_LABEL_NAMES = (
    CriterionSupportStatus.SUPPORTED.value,
    CriterionSupportStatus.PARTIALLY_SUPPORTED.value,
    CriterionSupportStatus.NOT_ESTABLISHED.value,
    CriterionSupportStatus.CONTRADICTED.value,
)


def _resolve_model_label_map(id2label: dict[Any, str]) -> tuple[str, dict[str, int]]:
    """Detect whether checkpoint is 3-class MNLI or 4-class fine-tuned rubric NLI."""
    normalized = {int(k): str(v).lower().strip() for k, v in id2label.items()}

    if all(name in normalized.values() for name in FOUR_WAY_LABEL_NAMES):
        idx_map = {
            name: next(idx for idx, lbl in normalized.items() if lbl == name)
            for name in FOUR_WAY_LABEL_NAMES
        }
        return "4way", idx_map

    ent_idx = next((idx for idx, lbl in normalized.items() if "entail" in lbl), None)
    neu_idx = next((idx for idx, lbl in normalized.items() if "neutral" in lbl), None)
    con_idx = next((idx for idx, lbl in normalized.items() if "contradict" in lbl), None)
    if ent_idx is None or neu_idx is None or con_idx is None:
        raise ValueError(f"Could not resolve NLI labels from id2label={id2label}")
    return "3way", {"entailment": ent_idx, "neutral": neu_idx, "contradiction": con_idx}


def _resolve_nli_label_indices(id2label: dict[Any, str]) -> tuple[int, int, int]:
    """Read model.config.id2label dynamically for 3-class MNLI checkpoints."""
    mode, idx_map = _resolve_model_label_map(id2label)
    if mode != "3way":
        raise ValueError(f"Expected 3-class MNLI id2label, got 4-class: {id2label}")
    return idx_map["entailment"], idx_map["neutral"], idx_map["contradiction"]


class NLIVerifier:
    """Cross-Encoder NLI verifier scoring (Premise=Student Window, Hypothesis=Criterion)."""

    def __init__(
        self,
        config: NLIConfig | None = None,
        tokenizer: Any = None,
        model: Any = None,
    ) -> None:
        self.config = config or NLIConfig()
        self._tokenizer = tokenizer
        self._model = model
        self._device: str | None = None
        self._label_mode: str | None = None
        self._label_map: dict[str, int] | None = None

    def load(self) -> None:
        """Lazy-load NLI tokenizer and sequence classification model (offline cache first)."""
        if self._tokenizer is not None and self._model is not None:
            if self._label_map is None:
                self._label_mode, self._label_map = _resolve_model_label_map(
                    self._model.config.id2label
                )
            return

        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self.config.device == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self.config.device

        try:
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.config.model_id, local_files_only=True
            )
            self._model = AutoModelForSequenceClassification.from_pretrained(
                self.config.model_id, local_files_only=True
            )
        except OSError:
            self._tokenizer = AutoTokenizer.from_pretrained(self.config.model_id)
            self._model = AutoModelForSequenceClassification.from_pretrained(self.config.model_id)

        self._model.to(self._device)
        self._model.eval()
        self._label_mode, self._label_map = _resolve_model_label_map(self._model.config.id2label)

    def verify_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[NLIResult]:
        """Score a batch of (premise, hypothesis) pairs into NLIResult objects."""
        if not pairs:
            return []
        self.load()
        import torch

        mode = self._label_mode or "3way"
        lmap = self._label_map or {}
        device = self._device or "cpu"
        bs = max(1, self.config.batch_size)
        results: list[NLIResult] = []

        for start in range(0, len(pairs), bs):
            chunk = pairs[start : start + bs]
            premises = [p for p, _ in chunk]
            hypotheses = [h for _, h in chunk]

            encoded = self._tokenizer(
                premises,
                hypotheses,
                padding=True,
                truncation=True,
                max_length=self.config.max_length,
                return_tensors="pt",
            )
            if hasattr(encoded, "to"):
                encoded = encoded.to(device)

            with torch.no_grad():
                logits = self._model(**encoded).logits.detach().cpu().numpy()

            probs = _softmax(logits)
            for row in probs:
                if mode == "4way":
                    p_sup = float(row[lmap["supported"]])
                    p_par = float(row[lmap["partially_supported"]])
                    p_not = float(row[lmap["not_established"]])
                    p_con = float(row[lmap["contradicted"]])
                    raw_4 = [p_sup, p_par, p_not, p_con]
                    status = CriterionSupportStatus(FOUR_WAY_LABEL_NAMES[int(np.argmax(raw_4))])
                    # Project 4-class probs cleanly onto NLIResult's 3-way simplex invariant
                    e_p = p_sup + 0.5 * p_par
                    n_p = p_not + 0.5 * p_par
                    c_p = p_con
                else:
                    e_p = float(row[lmap["entailment"]])
                    n_p = float(row[lmap["neutral"]])
                    c_p = float(row[lmap["contradiction"]])
                    status = None

                total = e_p + n_p + c_p
                e_p, n_p, c_p = e_p / total, n_p / total, c_p / total
                if status is None:
                    status = map_nli_probs_to_status(e_p, n_p, c_p, config=self.config)
                results.append(
                    NLIResult(
                        entailment_prob=e_p,
                        neutral_prob=n_p,
                        contradiction_prob=c_p,
                        predicted_status=status,
                    )
                )

        return results

    def verify_question(
        self,
        cleaned_answer: CleanedAnswer,
        rubric: QuestionRubric,
        evidence_by_criterion: dict[str, list[EvidenceMatch]],
    ) -> dict[str, NLIResult]:
        """Verify every rubric criterion using retrieved context windows from the answer."""
        if not cleaned_answer.clean_full_text.strip():
            return {
                c.criterion_id: NLIResult(
                    entailment_prob=0.0,
                    neutral_prob=1.0,
                    contradiction_prob=0.0,
                    predicted_status=CriterionSupportStatus.NOT_ESTABLISHED,
                )
                for c in rubric.criteria
            }

        pairs: list[tuple[str, str]] = []
        crit_ids: list[str] = []

        for crit in rubric.criteria:
            matches = evidence_by_criterion.get(crit.criterion_id, [])
            if matches and len(cleaned_answer.sentences) > self.config.context_window_sentences:
                premise = build_context_window(
                    cleaned_answer.sentences,
                    anchor_sentence_text=matches[0].sentence_text,
                    window_size=self.config.context_window_sentences,
                )
            else:
                premise = cleaned_answer.clean_full_text
            pairs.append((premise, crit.description))
            crit_ids.append(crit.criterion_id)

        nli_results = self.verify_pairs(pairs)
        return dict(zip(crit_ids, nli_results))
