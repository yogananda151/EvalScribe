"""Unit tests for TrOCR subword confidence aggregation, CV runner, and OCR metrics."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from eval_ocr import compute_ocr_metrics
from exam_eval.cv import (
    PreprocessConfig,
    TrOCRConfig,
    TrOCRRecognizer,
    aggregate_subword_confidences,
    pad_line_for_aspect_ratio,
    run_cv_pipeline,
)


class _StubTokenizer:
    all_special_ids = [0, 2]

    def __init__(self, id_to_tok: dict[int, str], decoded_texts: list[str]) -> None:
        self._id_to_tok = id_to_tok
        self._decoded_texts = decoded_texts
        self._decode_idx = 0

    def convert_ids_to_tokens(self, ids: list[int]) -> list[str]:
        return [self._id_to_tok.get(i, "<unk>") for i in ids]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        text = self._decoded_texts[self._decode_idx % len(self._decoded_texts)]
        self._decode_idx += 1
        return text


class _StubProcessor:
    def __init__(self, id_to_tok: dict[int, str], decoded_texts: list[str]) -> None:
        self.tokenizer = _StubTokenizer(id_to_tok, decoded_texts)

    def __call__(self, images, return_tensors: str = "pt"):
        n = len(images)
        return SimpleNamespace(pixel_values=torch.zeros((n, 3, 384, 384), dtype=torch.float32))


class _StubTrOCRModel:
    def __init__(self, seq_rows: list[list[int]], log_probs: list[list[float]]) -> None:
        self._seq_rows = seq_rows
        self._log_probs = log_probs

    def generate(self, pixel_values, **kwargs):
        n = pixel_values.shape[0]
        rows = [self._seq_rows[i % len(self._seq_rows)] for i in range(n)]
        seq = torch.tensor(rows, dtype=torch.long)
        beam_idx = torch.zeros_like(seq[:, 1:]) if kwargs.get("num_beams", 1) > 1 else None
        return SimpleNamespace(sequences=seq, scores=(), beam_indices=beam_idx)

    def compute_transition_scores(self, sequences, scores, beam_indices=None, normalize_logits=True):
        n = sequences.shape[0]
        rows = [self._log_probs[i % len(self._log_probs)] for i in range(n)]
        return torch.tensor(rows, dtype=torch.float32)


def test_aggregate_subword_confidences_groups_roberta_words() -> None:
    tokens = ["Ġlearn", "ing", "Ġpat", "terns"]
    probs = [0.95, 0.90, 0.85, 0.55]
    words, line_conf = aggregate_subword_confidences(tokens, probs, uncertain_threshold=0.70)

    assert [w.word for w in words] == ["learning", "patterns"]
    assert words[0].raw_prob == pytest.approx(0.90)
    assert words[0].is_uncertain is False
    assert words[1].raw_prob == pytest.approx(0.55)
    assert words[1].is_uncertain is True
    assert 0.70 < line_conf < 0.85


def test_pad_line_for_aspect_ratio() -> None:
    wide = Image.new("RGB", (1200, 50), color=(255, 255, 255))
    padded = pad_line_for_aspect_ratio(wide, max_aspect_ratio=6.0)
    assert padded.size == (1200, 200)
    unchanged = pad_line_for_aspect_ratio(wide, max_aspect_ratio=None)
    assert unchanged.size == (1200, 50)


def test_trocr_recognizer_stub_inference() -> None:
    id_to_tok = {10: "ĠMachine", 11: "Ġlearning", 12: "."}
    proc = _StubProcessor(id_to_tok, ["Machine learning."])
    model = _StubTrOCRModel(
        seq_rows=[[0, 10, 11, 12, 2]],
        log_probs=[[np.log(0.96), np.log(0.60), np.log(0.99), np.log(0.99)]],
    )
    rec = TrOCRRecognizer(TrOCRConfig(num_beams=4), processor=proc, model=model)
    dummy_crop = np.full((48, 300), 255, dtype=np.uint8)
    preds = rec.recognize_batch([dummy_crop])

    assert len(preds) == 1
    assert preds[0].text == "Machine learning."
    assert [w.word for w in preds[0].word_confidences] == ["Machine", "learning."]
    assert preds[0].word_confidences[1].is_uncertain is True


def test_end_to_end_cv_pipeline_on_mendeley_with_stub(tmp_path: Path) -> None:
    pdf_path = Path("data/raw/mendeley/Student_Pdf/Student_1.pdf")
    if not pdf_path.exists():
        pytest.skip("Mendeley Student_1.pdf not present")

    id_to_tok = {10: "21.", 11: "ĠSupervised", 12: "Ġlearning"}
    proc = _StubProcessor(id_to_tok, ["21. Supervised learning"])
    model = _StubTrOCRModel(
        seq_rows=[[0, 10, 11, 12, 2]],
        log_probs=[[np.log(0.95), np.log(0.92), np.log(0.91), np.log(0.99)]],
    )
    rec = TrOCRRecognizer(TrOCRConfig(num_beams=1, batch_size=8), processor=proc, model=model)

    result = run_cv_pipeline(
        inputs=pdf_path,
        sheet_id="m1_e2e",
        student_id="Student_1",
        work_dir=tmp_path,
        recognizer=rec,
        valid_question_numbers=set(range(1, 36)),
        ignore_mcq_numbers=set(range(1, 21)),
        dpi=150,
        max_long_edge_px=2000,
        preprocess_cfg=PreprocessConfig(apply_denoise=False),
    )

    assert len(result.pages) == 4
    assert 4 in result.skipped_blank_pages
    assert len(result.recognized_lines) > 10
    assert any(ans.question_id == "Q21" for ans in result.answers)


def test_compute_ocr_metrics() -> None:
    refs = ["Machine learning identifies patterns"]
    hyps = ["Machine learning identifies patents"]
    metrics = compute_ocr_metrics(refs, hyps)
    assert metrics["num_lines"] == 1
    assert 0.0 < metrics["cer"] < 0.15
    assert metrics["wer"] == pytest.approx(0.25)
    assert metrics["tech_term_error_rate"] == pytest.approx(0.25)
