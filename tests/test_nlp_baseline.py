"""Unit tests for Phase 3 NLP cleaner, SBERT retriever, NLI verifier, and eval helpers."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from eval_nlp import map_scientsbank_label
from exam_eval.nlp import (
    NLIConfig,
    NLIVerifier,
    RetrieverConfig,
    SemanticRetriever,
    build_context_window,
    clean_ocr_fragment,
    clean_recognized_answer,
    map_nli_probs_to_status,
    split_sentences_preserving_abbreviations,
    wrap_clean_text_as_recognized_answer,
)
from exam_eval.nlp.nli_verifier import _resolve_nli_label_indices
from exam_eval.schemas import (
    BoundingBox,
    CriterionSupportStatus,
    QuestionRubric,
    RecognizedAnswer,
    RecognizedLine,
    RubricCriterion,
)


class _StubEmbedder:
    """Deterministic bag-of-keywords embedder for unit testing cosine retrieval."""

    def encode(self, texts, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False):
        vocab = ["data", "pattern", "accuracy", "outlier", "cluster"]
        vecs = []
        for t in texts:
            low = t.lower()
            v = [1.0 if kw in low else 0.0 for kw in vocab]
            if sum(v) == 0:
                v = [0.1] * len(vocab)
            vecs.append(v)
        return np.array(vecs, dtype=np.float32)


class _StubNLITokenizer:
    def __call__(self, premises, hypotheses, padding=True, truncation=True, max_length=512, return_tensors="pt"):
        return {"input_ids": torch.zeros((len(premises), 8), dtype=torch.long)}


class _StubNLIModel:
    def __init__(self, id2label: dict[int, str], logits_rows: list[list[float]]) -> None:
        self.config = SimpleNamespace(id2label=id2label)
        self._logits_rows = logits_rows

    def __call__(self, **kwargs):
        n = kwargs["input_ids"].shape[0]
        rows = [self._logits_rows[i % len(self._logits_rows)] for i in range(n)]
        return SimpleNamespace(logits=torch.tensor(rows, dtype=torch.float32))


def test_clean_ocr_fragment_and_abbreviation_splitter() -> None:
    raw = 'which we give " labeled data as input . e.g. K.NN uses 1.5 scale !'
    cleaned = clean_ocr_fragment(raw)
    assert '"' not in cleaned
    assert "input. e.g." in cleaned

    sents = split_sentences_preserving_abbreviations(
        "M.1 memorizes training data e.g. 99% accuracy. K.NN requires normalization."
    )
    assert len(sents) == 2
    assert sents[0].startswith("M.1 memorizes")
    assert sents[1] == "K.NN requires normalization."


def test_clean_recognized_answer_stitches_hyphens_and_maps_lines() -> None:
    ans = RecognizedAnswer(
        student_id="Student_1",
        sheet_id="Student_1",
        question_id="Q28",
        page_numbers=[2],
        lines=[
            RecognizedLine(
                line_id="l1",
                sheet_id="Student_1",
                question_id="Q28",
                page_number=2,
                bbox=BoundingBox(x1=100, y1=100, x2=900, y2=140),
                text="Data pre-",
                line_confidence=0.90,
            ),
            RecognizedLine(
                line_id="l2",
                sheet_id="Student_1",
                question_id="Q28",
                page_number=2,
                bbox=BoundingBox(x1=100, y1=150, x2=900, y2=190),
                text='processing removes " missing values .',
                line_confidence=0.92,
            ),
            RecognizedLine(
                line_id="l3",
                sheet_id="Student_1",
                question_id="Q28",
                page_number=2,
                bbox=BoundingBox(x1=100, y1=200, x2=900, y2=240),
                text="It cleans noisy inputs .",
                line_confidence=0.95,
            ),
        ],
        full_text="Data pre-\nprocessing...",
    )

    cleaned = clean_recognized_answer(ans)
    assert "preprocessing removes missing values." in cleaned.clean_full_text
    assert len(cleaned.sentences) == 2
    assert cleaned.sentences[0].contributing_line_ids == ["l1", "l2"]
    assert cleaned.sentences[1].line_id == "l3"
    assert cleaned.sentences[1].bbox.y1 == 200


def test_semantic_retriever_and_context_window() -> None:
    wrapped = wrap_clean_text_as_recognized_answer(
        question_id="Q1",
        student_id="stu_1",
        text="Supervised models learn from labeled data. They detect subtle patterns. This improves accuracy.",
    )
    cleaned = clean_recognized_answer(wrapped)
    rubric = QuestionRubric(
        question_id="Q1",
        question_text="Explain ML.",
        reference_answer="ML learns patterns from data.",
        max_marks=2.0,
        criteria=[
            RubricCriterion(criterion_id="C1", description="Learning from labeled data", max_marks=1.0),
            RubricCriterion(criterion_id="C2", description="Identifying pattern structures", max_marks=1.0),
        ],
    )

    retriever = SemanticRetriever(RetrieverConfig(top_k_sentences=2), model=_StubEmbedder())
    matches = retriever.retrieve_for_question(cleaned, rubric)

    assert "data" in matches["C1"][0].sentence_text.lower()
    assert "pattern" in matches["C2"][0].sentence_text.lower()
    win = build_context_window(cleaned.sentences, matches["C2"][0].sentence_text, window_size=2)
    assert len(win.split(".")) >= 2


def test_nli_label_resolution_and_four_way_mapping() -> None:
    # Check both MoritzLaurer order and cross-encoder order
    assert _resolve_nli_label_indices({0: "entailment", 1: "neutral", 2: "contradiction"}) == (0, 1, 2)
    assert _resolve_nli_label_indices({0: "contradiction", 1: "entailment", 2: "neutral"}) == (1, 2, 0)

    assert map_nli_probs_to_status(0.85, 0.10, 0.05) == CriterionSupportStatus.SUPPORTED
    assert map_nli_probs_to_status(0.50, 0.40, 0.10) == CriterionSupportStatus.PARTIALLY_SUPPORTED
    assert map_nli_probs_to_status(0.15, 0.75, 0.10) == CriterionSupportStatus.NOT_ESTABLISHED
    assert map_nli_probs_to_status(0.05, 0.15, 0.80) == CriterionSupportStatus.CONTRADICTED


def test_nli_verifier_stub_handles_reordered_labels() -> None:
    # Model outputs [contradiction=0, entailment=1, neutral=2]
    stub_model = _StubNLIModel(
        id2label={0: "contradiction", 1: "entailment", 2: "neutral"},
        logits_rows=[[-2.0, 4.0, -1.0], [4.0, -2.0, -1.0]],
    )
    verifier = NLIVerifier(NLIConfig(), tokenizer=_StubNLITokenizer(), model=stub_model)
    res = verifier.verify_pairs([("Premise A", "Hyp A"), ("Premise B", "Hyp B")])
    assert res[0].predicted_status == CriterionSupportStatus.SUPPORTED
    assert res[1].predicted_status == CriterionSupportStatus.CONTRADICTED


def test_scientsbank_label_mapping() -> None:
    assert map_scientsbank_label("correct") == "supported"
    assert map_scientsbank_label("partially_correct_incomplete") == "partially_supported"
    assert map_scientsbank_label("irrelevant") == "not_established"
    assert map_scientsbank_label("non_domain") == "not_established"
    assert map_scientsbank_label("contradictory") == "contradicted"
