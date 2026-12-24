"""Lightweight CPU-safe unit tests for Batch A research upgrades."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image, ImageDraw

from eval_ocr import compute_ocr_metrics, compute_per_line_cers
from exam_eval.cv.trocr_recognizer import TrOCRConfig
from exam_eval.metrics import (
    bootstrap_ci_95,
    compute_ink_box_f1,
    detect_ocr_output_failures,
    mcnemar_test,
    paired_bootstrap_diff_ci,
    paired_wilcoxon_test,
)
from train_trocr import (
    CHAR_STROKE_DIRECTIONS,
    STROKE_BITS_PER_CHAR,
    TROCR_MODEL_PRESETS,
    StrokeAuxHead,
    augment_handwriting_crop,
    build_stroke_target_tensor,
    encode_char_stroke_code,
    encode_token_stroke_target,
    resolve_trocr_special_tokens,
    select_decoder_supervision_layers,
)


def test_trocr_default_max_new_tokens_is_128() -> None:
    assert TrOCRConfig().max_new_tokens == 128
    assert TROCR_MODEL_PRESETS["base"] == "microsoft/trocr-base-handwritten"
    assert TROCR_MODEL_PRESETS["large"] == "microsoft/trocr-large-handwritten"


def test_resolve_trocr_special_tokens_preserves_pretrained_ids() -> None:
    from types import SimpleNamespace

    cfg = SimpleNamespace(
        decoder_start_token_id=None,
        pad_token_id=None,
        eos_token_id=None,
        decoder=SimpleNamespace(decoder_start_token_id=2, pad_token_id=1, eos_token_id=2),
    )
    tok = SimpleNamespace(cls_token_id=0, pad_token_id=1, sep_token_id=2, eos_token_id=2)
    assert resolve_trocr_special_tokens(cfg, tok) == (2, 1, 2)


def test_detect_ocr_output_failures() -> None:
    assert detect_ocr_output_failures("   ") == ["empty"]
    assert "caption_or_refusal" in detect_ocr_output_failures("This image shows handwritten notes.")
    assert "caption_or_refusal" in detect_ocr_output_failures("I'm sorry, I cannot read this.")

    repeated = " ".join(["machine learning enables pattern"] * 6)
    assert "repetition_loop" in detect_ocr_output_failures(repeated)

    assert "very_short" in detect_ocr_output_failures("ab", min_chars=3)
    assert detect_ocr_output_failures("Machine learning extracts patterns from data.", min_chars=3) == []


def test_compute_ink_box_f1_prefers_tight_boxes() -> None:
    img = np.full((100, 200), 255, dtype=np.uint8)
    # Dark ink rectangle at y=30..50, x=20..120
    img[30:50, 20:120] = 0

    tight = compute_ink_box_f1(img, [(20, 30, 120, 50)])
    loose = compute_ink_box_f1(img, [(0, 0, 200, 100)])
    missed = compute_ink_box_f1(img, [(130, 60, 190, 90)])

    assert tight["ink_recall"] == pytest.approx(1.0)
    assert tight["box_precision"] == pytest.approx(1.0)
    assert tight["ink_f1"] == pytest.approx(1.0)
    assert loose["ink_recall"] == pytest.approx(1.0)
    assert loose["ink_f1"] < tight["ink_f1"]
    assert missed["ink_f1"] == pytest.approx(0.0)


def test_statistical_helpers_and_edge_cases() -> None:
    ci = bootstrap_ci_95([0.1, 0.2, 0.15, 0.25, 0.18], n_resamples=500, seed=42)
    assert ci["ci_low"] <= ci["mean"] <= ci["ci_high"]

    a = [0.40, 0.35, 0.50, 0.45, 0.38, 0.42, 0.48, 0.41]
    b = [0.10, 0.12, 0.15, 0.11, 0.09, 0.14, 0.13, 0.10]
    pdiff = paired_bootstrap_diff_ci(a, b, n_resamples=500, seed=42)
    assert pdiff["mean_diff_b_minus_a"] < 0.0
    assert pdiff["significant"] is True

    wx = paired_wilcoxon_test(a, b)
    assert wx["significant_0_05"] is True

    # All-zero differences must not raise ValueError
    wx_zero = paired_wilcoxon_test([0.2, 0.3, 0.4], [0.2, 0.3, 0.4])
    assert wx_zero["p_value"] == pytest.approx(1.0)
    assert wx_zero["significant_0_05"] is False

    # McNemar exact test
    mc = mcnemar_test([False] * 10 + [True] * 2, [True] * 10 + [False] * 2)
    assert mc["method"] == "exact_binomial"
    assert mc["significant_0_05"] is True

    mc_same = mcnemar_test([True, False], [True, False])
    assert mc_same["p_value"] == pytest.approx(1.0)


def test_eval_ocr_capped_median_and_failure_audit() -> None:
    refs = ["hello world example", "deep learning model"]
    # First line has massive runaway repetition (>100% CER); second is exact match
    hyps = [" ".join(["hello world example foo bar baz"] * 5), "deep learning model"]
    m = compute_ocr_metrics(refs, hyps)
    line_cers = compute_per_line_cers(refs, hyps)

    assert len(line_cers) == 2
    assert m["cer"] > 1.0
    assert m["capped_mean_cer"] == pytest.approx(0.5)
    assert m["median_cer"] > 0.5
    assert m["failed_line_rate"] == pytest.approx(0.5)
    assert m["failure_counts"].get("repetition_loop", 0) == 1
    assert len(m["cer_ci_95"]) == 2


def test_stroke_codes_uniqueness_and_table1_entries() -> None:
    # All 62 Latin letters + digits must have unique canonical direction sequences
    assert len(CHAR_STROKE_DIRECTIONS) == 62
    assert len(set(CHAR_STROKE_DIRECTIONS.values())) == 62

    # Spot-check Chandola et al. (2026) Table 1 entries verbatim
    assert CHAR_STROKE_DIRECTIONS["a"] == "LDRUDR"
    assert CHAR_STROKE_DIRECTIONS["o"] == "LDRU"
    assert CHAR_STROKE_DIRECTIONS["B"] == "UURDLRDL"
    assert CHAR_STROKE_DIRECTIONS["W"] == "DDRUDRUU"
    assert CHAR_STROKE_DIRECTIONS["f"] == "ULRRLUR"
    assert CHAR_STROKE_DIRECTIONS["t"] == "DDRLULRR"
    assert CHAR_STROKE_DIRECTIONS["s"] == "LDRDL"

    code_o = encode_char_stroke_code("o")
    assert code_o.shape == (STROKE_BITS_PER_CHAR,)
    assert set(code_o.tolist()).issubset({0.0, 1.0})
    # Step 1 = L (0,0,1,0), step 2 = D (0,1,0,0), step 3 = R (0,0,0,1), step 4 = U (1,0,0,0)
    assert code_o[:16].tolist() == [0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1, 1, 0, 0, 0]
    assert np.all(code_o[16:] == 0.0)

    tok_vec, valid = encode_token_stroke_target("Ġabc", max_chars_per_token=8)
    assert valid is True
    assert tok_vec.shape == (32 * 8,)
    assert np.array_equal(tok_vec[:32], encode_char_stroke_code("a"))
    assert np.all(tok_vec[96:] == 0.0)


def test_stroke_aux_head_layers_and_backward_step() -> None:
    assert select_decoder_supervision_layers(12) == [4, 8, 12]
    assert select_decoder_supervision_layers(6) == [2, 4, 6]

    class _MiniTok:
        all_special_ids = [0, 1, 2]
        _vocab = {10: "Ġcat", 11: "Ġdog", 12: "..."}

        def decode(self, ids, skip_special_tokens=True):
            return self._vocab.get(ids[0], "")

    tok = _MiniTok()
    targets, mask = build_stroke_target_tensor([[0, 10, 12, -100], [11, 2, -100, -100]], tok, max_chars_per_token=4)
    assert targets.shape == (2, 4, 32 * 4)
    assert mask.tolist() == [[False, True, False, False], [True, False, False, False]]

    # Simulate 12 decoder layers (+1 embedding entry at index 0 -> len 13)
    hidden = [torch.randn(2, 4, 16, requires_grad=True) for _ in range(13)]
    head = StrokeAuxHead(hidden_size=16, max_chars_per_token=4)
    loss = head.compute_loss(hidden, [4, 8, 12], targets, mask)
    assert torch.isfinite(loss)
    loss.backward()
    assert head.proj.weight.grad is not None
    assert float(head.proj.weight.grad.abs().sum()) > 0.0

    # Empty mask returns differentiable zero without NaN
    empty_loss = head.compute_loss(hidden, [4, 8, 12], targets, torch.zeros_like(mask))
    assert float(empty_loss.item()) == 0.0


def test_augment_handwriting_crop_preserves_shape_and_is_deterministic() -> None:
    base = Image.fromarray(np.full((48, 220, 3), 255, dtype=np.uint8))
    draw = ImageDraw.Draw(base)
    draw.line([(20, 24), (200, 24)], fill=(30, 30, 30), width=3)

    out1 = augment_handwriting_crop(base, random.Random(123))
    out2 = augment_handwriting_crop(base, random.Random(123))
    assert out1.size == base.size
    assert out1.mode == "RGB"
    assert np.array_equal(np.asarray(out1), np.asarray(out2))


def test_collect_split_samples_disk_cache_roundtrip(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import train_trocr

    calls = 0

    def _fake_collect(manifest_path, split, max_pages, exclude_strikeouts):
        nonlocal calls
        calls += 1
        return [
            {
                "sample_id": "s1",
                "line_id": "s1_l1",
                "gt_text": "gradient descent",
                "variants": {"clahe": np.full((32, 120), 240, dtype=np.uint8)},
            }
        ]

    monkeypatch.setattr(train_trocr, "collect_aligned_smhd_lines", _fake_collect)
    cache_dir = tmp_path / "cache"
    first = train_trocr._collect_split_samples("val", max_pages=2, variant="clahe", cache_dir=cache_dir)
    second = train_trocr._collect_split_samples("val", max_pages=2, variant="clahe", cache_dir=cache_dir)

    assert calls == 1
    assert len(first) == 1 and len(second) == 1
    assert first[0]["gt_text"] == "gradient descent"
    assert Path(second[0]["crop_path"]).exists()
