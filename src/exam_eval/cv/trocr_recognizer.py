"""Phase 2 (P2.6): Handwritten text recognition using TrOCR with beam search & token scores."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import numpy as np
from PIL import Image

from exam_eval.schemas import RecognizedLine, WordConfidence
from .confidence import (
    ConfidenceCalibrator,
    WordConfidenceFeatures,
    compute_line_ink_stats,
    compute_step_logit_stats,
    extract_word_uncertainty_features,
)
from .segmentation import LineSegment


@dataclass
class TrOCRConfig:
    """Configuration for TrOCR inference and decoding."""

    model_id: str = "microsoft/trocr-base-handwritten"
    num_beams: int = 4
    max_new_tokens: int = 128
    batch_size: int = 4
    device: str = "auto"
    aspect_pad_max_ratio: float | None = None
    uncertain_word_threshold: float = 0.70


@dataclass
class TrOCRPrediction:
    """Raw decoded text alongside sequence and word-level confidence scores."""

    text: str
    line_confidence: float
    word_confidences: list[WordConfidence]
    word_features: list[WordConfidenceFeatures] = field(default_factory=list)
    omission_suspected: bool = False


def to_rgb_pil(image: Image.Image | np.ndarray | Path | str) -> Image.Image:
    """Convert path, numpy grayscale/BGR array, or PIL Image to RGB PIL Image."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as img:
            return img.convert("RGB")
    if isinstance(image, Image.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return Image.fromarray(image, mode="L").convert("RGB")
        if image.ndim == 3 and image.shape[2] == 3:
            # OpenCV arrays are BGR; convert channel order to RGB
            return Image.fromarray(image[:, :, ::-1], mode="RGB")
        if image.ndim == 3 and image.shape[2] == 4:
            return Image.fromarray(image[:, :, [2, 1, 0]], mode="RGB")
    raise TypeError(f"Unsupported image input type: {type(image)}")


def pad_line_for_aspect_ratio(
    pil_img: Image.Image, max_aspect_ratio: float | None = None
) -> Image.Image:
    """Optionally pad tall/short whitespace vertically to cap extreme width/height squashing."""
    if max_aspect_ratio is None or max_aspect_ratio <= 0:
        return pil_img
    w, h = pil_img.size
    if w <= 0 or h <= 0:
        return pil_img
    target_h = int(math.ceil(w / max_aspect_ratio))
    if target_h <= h:
        return pil_img
    canvas = Image.new("RGB", (w, target_h), color=(255, 255, 255))
    top_offset = (target_h - h) // 2
    canvas.paste(pil_img, (0, top_offset))
    return canvas


def aggregate_subword_confidences(
    tokens: Sequence[str],
    token_probs: Sequence[float],
    uncertain_threshold: float = 0.70,
) -> tuple[list[WordConfidence], float]:
    """Aggregate RoBERTa BPE subword probabilities into conservative word confidences."""
    words: list[WordConfidence] = []
    current_chars: list[str] = []
    current_probs: list[float] = []
    current_indices: list[int] = []

    for idx, (tok, prob) in enumerate(zip(tokens, token_probs)):
        clean_prob = max(0.0, min(1.0, float(prob)))
        starts_new_word = tok.startswith("Ġ") or tok.startswith(" ")
        stripped_tok = tok.lstrip("Ġ ")

        if starts_new_word and current_chars:
            word_str = "".join(current_chars).strip()
            if word_str:
                min_p = min(current_probs)
                words.append(
                    WordConfidence(
                        word=word_str,
                        raw_prob=min_p,
                        is_uncertain=min_p < uncertain_threshold,
                        token_indices=list(current_indices),
                    )
                )
            current_chars = []
            current_probs = []
            current_indices = []

        if stripped_tok:
            current_chars.append(stripped_tok)
            current_probs.append(clean_prob)
            current_indices.append(idx)

    if current_chars:
        word_str = "".join(current_chars).strip()
        if word_str:
            min_p = min(current_probs)
            words.append(
                WordConfidence(
                    word=word_str,
                    raw_prob=min_p,
                    is_uncertain=min_p < uncertain_threshold,
                    token_indices=list(current_indices),
                )
            )

    if not token_probs:
        return words, 1.0

    # Geometric mean of token probabilities avoids over-penalizing longer lines
    log_sum = sum(math.log(max(float(p), 1e-9)) for p in token_probs)
    line_conf = max(0.0, min(1.0, math.exp(log_sum / len(token_probs))))
    return words, line_conf


class TrOCRRecognizer:
    """Lazy-loading wrapper around Hugging Face TrOCR for single-line OCR."""

    def __init__(
        self,
        config: TrOCRConfig | None = None,
        processor: Any = None,
        model: Any = None,
        calibrator: ConfidenceCalibrator | None = None,
    ) -> None:
        self.config = config or TrOCRConfig()
        self._processor = processor
        self._model = model
        self.calibrator = calibrator
        self._device: str | None = None

    def load(self) -> None:
        """Load TrOCRProcessor and VisionEncoderDecoderModel onto target device."""
        if self._processor is not None and self._model is not None:
            return
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        if self.config.device == "auto":
            self._device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._device = self.config.device

        try:
            self._processor = TrOCRProcessor.from_pretrained(
                self.config.model_id, local_files_only=True
            )
            self._model = VisionEncoderDecoderModel.from_pretrained(
                self.config.model_id, local_files_only=True
            )
        except OSError:
            self._processor = TrOCRProcessor.from_pretrained(self.config.model_id)
            self._model = VisionEncoderDecoderModel.from_pretrained(self.config.model_id)
        self._model.to(self._device)
        self._model.eval()

    def recognize_batch(
        self, images: Sequence[Image.Image | np.ndarray | Path | str]
    ) -> list[TrOCRPrediction]:
        """Run TrOCR beam search over a batch of single-line images."""
        if not images:
            return []
        self.load()
        import torch

        device = self._device or "cpu"
        pil_images = [
            pad_line_for_aspect_ratio(
                to_rgb_pil(img), max_aspect_ratio=self.config.aspect_pad_max_ratio
            )
            for img in images
        ]

        results: list[TrOCRPrediction] = []
        bs = max(1, self.config.batch_size)
        special_ids = set(getattr(self._processor.tokenizer, "all_special_ids", []) or [])

        for start in range(0, len(pil_images), bs):
            chunk = pil_images[start : start + bs]
            pixel_values = self._processor(images=chunk, return_tensors="pt").pixel_values.to(device)

            with torch.no_grad():
                gen_kwargs: dict[str, Any] = {
                    "num_beams": self.config.num_beams,
                    "max_new_tokens": self.config.max_new_tokens,
                    "return_dict_in_generate": True,
                    "output_scores": True,
                }
                if self.config.num_beams > 1:
                    gen_kwargs["early_stopping"] = True
                outputs = self._model.generate(pixel_values, **gen_kwargs)

            beam_indices = outputs.beam_indices if self.config.num_beams > 1 else None
            transition_scores = self._model.compute_transition_scores(
                outputs.sequences,
                outputs.scores,
                beam_indices=beam_indices,
                normalize_logits=True,
            )

            seq_tensor = outputs.sequences[:, 1:]  # Drop decoder_start_token
            raw_scores_tuple = getattr(outputs, "scores", None)
            for row_idx in range(seq_tensor.shape[0]):
                raw_ids = seq_tensor[row_idx].tolist()
                raw_scores = transition_scores[row_idx].tolist()
                beam_row = (
                    beam_indices[row_idx].tolist() if beam_indices is not None else None
                )

                kept_tokens: list[str] = []
                kept_probs: list[float] = []
                kept_entropies: list[float] = []
                kept_margins: list[float] = []
                for step_idx, (tok_id, log_p) in enumerate(zip(raw_ids, raw_scores)):
                    if tok_id in special_ids:
                        continue
                    tok_str = self._processor.tokenizer.convert_ids_to_tokens([tok_id])[0]
                    prob = math.exp(float(log_p)) if math.isfinite(float(log_p)) else 0.0
                    ent, marg = compute_step_logit_stats(
                        raw_scores_tuple, beam_row, row_idx, step_idx, prob
                    )
                    kept_tokens.append(tok_str)
                    kept_probs.append(prob)
                    kept_entropies.append(ent)
                    kept_margins.append(marg)

                decoded = self._processor.tokenizer.decode(
                    [tid for tid in raw_ids if tid not in special_ids],
                    skip_special_tokens=True,
                ).strip()
                word_confs, line_conf = aggregate_subword_confidences(
                    kept_tokens,
                    kept_probs,
                    uncertain_threshold=self.config.uncertain_word_threshold,
                )
                ink_stats = compute_line_ink_stats(chunk[row_idx], decoded)
                word_feats = extract_word_uncertainty_features(
                    kept_tokens,
                    kept_probs,
                    token_entropies=kept_entropies,
                    token_margins=kept_margins,
                    chars_per_100_ink_px=ink_stats.chars_per_100_ink_px,
                )
                if self.calibrator is not None:
                    feat_map = {tuple(wf.token_indices): wf for wf in word_feats}
                    calibrated_wcs: list[WordConfidence] = []
                    for wc in word_confs:
                        wf = feat_map.get(tuple(wc.token_indices))
                        err_p = (
                            self.calibrator.predict_error_prob(wf)
                            if wf is not None
                            else self.calibrator.predict_from_word_confidence(wc)
                        )
                        unc = (
                            err_p >= self.calibrator.error_threshold
                            or wc.raw_prob < self.config.uncertain_word_threshold
                        )
                        calibrated_wcs.append(
                            wc.model_copy(
                                update={
                                    "calibrated_error_prob": round(err_p, 4),
                                    "is_uncertain": unc,
                                }
                            )
                        )
                    word_confs = calibrated_wcs

                results.append(
                    TrOCRPrediction(
                        text=decoded,
                        line_confidence=line_conf,
                        word_confidences=word_confs,
                        word_features=word_feats,
                        omission_suspected=ink_stats.omission_suspected,
                    )
                )

        return results

    def recognize_segments(
        self,
        segments: Sequence[LineSegment],
        student_id: str,
        enable_prefix_q_probe: bool = True,
        flush_left_tolerance_px: int = 75,
    ) -> list[tuple[RecognizedLine, str, str]]:
        """Recognize body lines, optional left-margin crops, and flush-left prefix tokens."""
        if not segments:
            return []

        body_preds = self.recognize_batch([seg.crop_path for seg in segments])

        margin_indices = [i for i, seg in enumerate(segments) if seg.margin_crop_path]
        margin_texts: dict[int, str] = {}
        if margin_indices:
            margin_preds = self.recognize_batch(
                [segments[i].margin_crop_path for i in margin_indices]  # type: ignore[misc]
            )
            for idx, pred in zip(margin_indices, margin_preds):
                margin_texts[idx] = pred.text

        prefix_texts: dict[int, str] = {}
        if enable_prefix_q_probe:
            # Find each page's leftmost written line edge so only flush-left lines get probed
            page_min_x: dict[int, int] = {}
            for seg in segments:
                pno = seg.page_number
                if pno not in page_min_x or seg.bbox.x1 < page_min_x[pno]:
                    page_min_x[pno] = seg.bbox.x1

            prefix_indices: list[int] = []
            prefix_crops: list[Image.Image] = []
            for idx, seg in enumerate(segments):
                if seg.margin_crop_path:
                    continue
                if seg.bbox.x1 <= page_min_x[seg.page_number] + flush_left_tolerance_px:
                    pil_line = to_rgb_pil(seg.crop_path)
                    lw, lh = pil_line.size
                    if lw > int(lh * 2.5):
                        crop = pil_line.crop((0, 0, min(lw, int(lh * 2.2)), lh))
                        prefix_indices.append(idx)
                        prefix_crops.append(crop)

            if prefix_crops:
                prefix_preds = self.recognize_batch(prefix_crops)
                for idx, pred in zip(prefix_indices, prefix_preds):
                    prefix_texts[idx] = pred.text

        recognized: list[tuple[RecognizedLine, str, str]] = []
        for idx, (seg, pred) in enumerate(zip(segments, body_preds)):
            has_uncertain = any(w.is_uncertain for w in pred.word_confidences) or pred.omission_suspected
            line_model = RecognizedLine(
                line_id=seg.line_id,
                sheet_id=seg.sheet_id,
                question_id="UNASSIGNED",
                page_number=seg.page_number,
                bbox=seg.bbox,
                crop_path=seg.crop_path,
                text=pred.text,
                line_confidence=pred.line_confidence,
                word_confidences=pred.word_confidences,
                reprocessed=False,
                omission_suspected=pred.omission_suspected,
                needs_ocr_review=has_uncertain,
            )
            recognized.append((line_model, margin_texts.get(idx, ""), prefix_texts.get(idx, "")))
        return recognized
