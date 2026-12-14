# EvalScribe

**An Intelligent Framework for Automated Evaluation of Handwritten Theory Examination Answers**

EvalScribe is an end-to-end, confidence-aware AI evaluation system for handwritten English theory exam scripts. Rather than blindly feeding raw OCR output into an LLM prompt for holistic scoring, EvalScribe separates **perception (Computer Vision)**, **semantic grounding (NLP + NLI + structured LLM)**, **deterministic rubric math (Python engine)**, and **confidence-aware faculty verification (Human-in-the-Loop)**.

---

## System Overview & Core Principles

```text
Scanned PDF / Page Images
  │
  ▼  1. Computer Vision Pipeline (src/exam_eval/cv/)
  │     Ingestion -> Preprocessing -> Blank/Bleed Filter & Layout ->
  │     Line Segmentation -> TrOCR + Prefix Q-Probe -> Question Mapper
  │
  │  [Typed Contract: RecognizedAnswer JSON + line bboxes + word confidences]
  ▼
  │  2. NLP & LLM Evaluation Pipeline (Phase 3–4, upcoming)
  │     Domain-Safe Cleaner -> SBERT Evidence Localization ->
  │     DeBERTa NLI Verification -> Structured JSON LLM Criterion Assessment
  │
  │  [Typed Contract: CriterionEvaluation JSON]
  ▼
  │  3. Deterministic Scoring & Confidence Gate (Phase 4–5, upcoming)
  │     Pure Python Rubric Math + OCR/NLI/LLM Disagreement Routing ->
  │     Preliminary Marks or Faculty Review Dashboard (Phase 7)
```

---

## Hardware & Compute Strategy (Hybrid)

Designed for **Windows ARM64 (`Snapdragon X Elite`, 16 GB shared RAM, no NVIDIA CUDA)** paired with **Google Colab GPU**:

- **Local Development (`.venv` on `Python 3.13.17 AMD64`):**
  - Uses `AMD64` Python under Windows emulation for broad pre-built `win_amd64` wheel support (`torch+cpu`, `opencv-python-headless`, `pymupdf`, `transformers`).
  - Runs OpenCV/PyMuPDF pipelines, Pydantic contracts, deterministic scoring, confidence calibration, small-sample inference verification (`1–2` scripts sequentially), and the Phase 7 FastAPI + React web app.
- **Google Colab GPU (Free T4 16 GB VRAM):**
  - Runs batch TrOCR inference across full multi-script datasets and Phase 6 model fine-tuning (`TrOCR Model 2`, `DeBERTa NLI`).
- **Phase 4 LLM:** Configured via `.env` (API provider or Colab `Qwen2.5-7B-Instruct` endpoint) so 16 GB local RAM is never exhausted.

---

## Repository Structure

```text
EvalScribe/
├── pyproject.toml                       # Package & modular extras ([dev], [cv], [nlp], [backend])
├── roadmap.html                         # Interactive 9-phase (43-task) local progress tracker
├── .env.example                         # Environment configuration template
├── configs/
│   ├── cv_config.yaml                   # DPI, preprocessing, layout, TrOCR, confidence params
│   ├── nlp_config.yaml                  # Retriever, NLI, LLM, verification gate params
│   └── templates/
│       └── answer_sheet_a4.html         # Standardized printable A4 sheet for custom collection
├── src/exam_eval/
│   ├── schemas/                         # Typed Pydantic v2 contracts across all modules
│   │   ├── common.py                    # BoundingBox, ReviewStatus
│   │   ├── cv_models.py                 # PageImage, WordConfidence, RecognizedLine, CharSpanMapping, RecognizedAnswer
│   │   ├── rubric_models.py             # RubricCriterion, QuestionRubric, ExamRubric
│   │   ├── nlp_models.py                # CriterionSupportStatus, EvidenceMatch, NLIResult, CriterionEvaluation
│   │   └── scoring_models.py            # CriterionScore, QuestionScore, EvaluationResult
│   ├── cv/                              # Phase 2 Computer Vision pipeline (implemented & tested)
│   │   ├── ingestion.py                 # PDF-to-PNG (PyMuPDF) & EXIF image normalization
│   │   ├── preprocess.py                # Denoise, deskew, CLAHE, separate binary masks
│   │   ├── layout.py                    # Blank/bleed-through rejection & margin/header masking
│   │   ├── segmentation.py              # Horizontal projection + valley splitting line extraction
│   │   ├── trocr_recognizer.py          # TrOCR inference, BPE->word confidence, flush-left prefix probe
│   │   ├── question_mapper.py           # Cross-page out-of-order question state machine
│   │   └── pipeline_cv.py               # End-to-end CV orchestrator (run_cv_pipeline)
│   ├── nlp/                             # Phase 3–4 (upcoming)
│   ├── scoring/                         # Phase 4–5 (upcoming)
│   └── pipeline/                        # End-to-end evaluation runner (upcoming)
├── experiments/
│   ├── audit_mendeley.py                # Audits Mendeley PDFs/CSV, extracts Q21–Q35, builds splits
│   ├── audit_smhd.py                    # Pairs SMHD scans/transcripts, flags '#' strikeouts, builds splits
│   ├── fetch_hf_datasets.py             # Caches & audits SciEntsBank, MohlerASAG, ASAG2024
│   ├── export_mendeley_crops.py         # Exports pre-cropped lines for manual transcription (P1.3)
│   └── eval_ocr.py                      # Evaluates CER, WER, Tech-Term Error & preprocessing ablation
├── data/                                # Git-ignored datasets, interim manifests, & annotations
├── tests/                               # Unit & real-data smoke tests (21 tests passing)
├── backend/                             # FastAPI backend (Phase 7)
└── frontend/                            # React + TypeScript portals (Phase 7)
```

---

## Completed Milestones & Technical Details

### Phase 0 — Scaffold & Typed Data Contracts (`P0.1`–`P0.4`)
- Initialized editable package `exam-eval`, `.gitignore` (excluding raw datasets, crops, checkpoints, `.env`, `.venv/`), YAML configs, and strict Pydantic v2 models enforcing:
  - Positive bounding-box geometry (`x2 > x1`, `y2 > y1`) and valid character-span offsets
  - Rubric weight sums matching `max_marks` and `total_marks` (with duplicate ID rejection)
  - NLI probability simplex invariant (`entailment + neutral + contradiction ≈ 1.0`)
  - Score bounds (`0 <= awarded_marks <= max_marks`)

### Phase 1 — Dataset Auditing & Template Design (`P1.2`, `P1.4`, `P1.5` + `SMHD-forms`)
Note that **CV and NLP use separate specialized datasets during training/benchmarking** (image-to-text vs. text-to-grade) and meet on paired end-to-end exam scripts (**Mendeley** + **Custom Pilot**):

1. **Mendeley Exam Dataset (`experiments/audit_mendeley.py`):**
   - Verified `50 / 50` student PDFs (`200` pages total, `0` embedded text layers).
   - Separated Part I MCQs (`Q1`–`Q20`) from Part II Short Answers (`Q21`–`Q35`, 2 marks each, `30` marks total).
   - Audited `565` scored short-answer cells, `182` blanks, `2` `NC` tags, `1` `NM` tag, and caught real teacher CSV anomalies (`Student_11` Q34 recorded as `4.0` on a 2-mark question; `Student_12` computed sum `21.0` vs. recorded `19.0`—illustrating why deterministic scoring is necessary).
   - Generated writer-disjoint splits (`35` train / `8` val / `7` test) and exported `433` pre-cropped validation lines via `experiments/export_mendeley_crops.py` for `P1.3` line transcription.
2. **SMHD-forms Academic Handwriting (`experiments/audit_smhd.py`):**
   - Audited `323` paired real student pages (`5,659` transcribed lines across Biology, English, Environmental Science, EssayBased, Notes Based, Physics, and Summary; `1,229` lines containing `#` student strikeouts), excluded `33` Mathematics pages (out of initial scope), and created `226 / 48 / 49` page splits.
3. **Hugging Face ASAG Corpora (`experiments/fetch_hf_datasets.py`, text-only):**
   - `nkazi/SciEntsBank`: `10,804` rows (`train` `4,969`, `test_ua` `540`, `test_uq` `733`, `test_ud` `4,562`) with 5-way correctness labels (`correct`, `contradictory`, `partially_correct_incomplete`, `irrelevant`, `non_domain`).
   - `nkazi/MohlerASAG`: `2,442` rows (`open_ended` `2,273`, `close_ended` `169`).
   - `Meyerger/ASAG2024`: `18,988` rows (`train` `15,190`, `validation` `1,899`, `test` `1,899`) loaded from root `.parquet` splits.
4. **Standardized A4 Template (`configs/templates/answer_sheet_a4.html`):**
   - Printable A4 layout with corner alignment fiducials, `14%` left `Q. No.` margin column, and faint horizontal row guides for custom pilot collection (`P1.6`).

### Phase 2 — Computer Vision Pipeline (`P2.1`–`P2.8` Complete)
1. **Document Ingestion (`ingestion.py`):**
   - Rasterizes PDFs via PyMuPDF with a `max_long_edge_px=2400` cap (preventing giant-mediabox PDFs from bloating to `5000+` px) and normalizes image EXIF orientation.
2. **Adaptive Preprocessing (`preprocess.py`):**
   - Applies non-local means denoising, projection-variance deskewing (`-12°` to `+12°`), and CLAHE (`ocr_gray`).
   - **Key design rule:** Computes `segmentation_mask` via Gaussian adaptive thresholding strictly on **`raw_gray` BEFORE CLAHE** so faint back-side bleed-through is not stretched into fake foreground lines—while keeping TrOCR inputs in smooth grayscale/CLAHE rather than hard binary images.
3. **Layout Analysis & Blank-Page Filtering (`layout.py`):**
   - Rejects blank/bleed-through back pages (`raw_gray < 165` dark-ink ratio threshold `0.0012` cleanly filtered `Student_1.pdf` Page 4 with `0.00000` dark ink ratio).
   - Uses wobble-tolerant horizontal dilation (`11×1`) + tall vertical morphological opening (`>= 12%` page height) to detect hand-drawn vertical margin dividers and erase structural margin/header lines from `clean_mask`.
4. **Handwritten Line Segmentation (`segmentation.py`):**
   - Uses horizontal bridging + smoothed row projection profiles to locate line bands, **recursive valley splitting** (when band height exceeds `1.85 × median_h`) to separate touching ascenders/descenders, raw-ink verification (`>= 60` dark pixels `< 165`) to reject ghost bleed-through boxes, and optional left-margin crops.
5. **TrOCR Inference, Subword Confidence & Prefix Question Probing (`trocr_recognizer.py`):**
   - Runs `microsoft/trocr-base-handwritten` (BEiT encoder + RoBERTa decoder, offline-first cache load) with beam search (`num_beams`).
   - Extracts generation transition scores (`compute_transition_scores(..., normalize_logits=True)`), groups RoBERTa `Ġ` subwords into words using `min(subword_probs)` as conservative word confidence, and computes geometric-mean `line_confidence`.
   - **Flush-left prefix probing:** Wide lines (`~1500 × 70` px) squashed to `384 × 384` shrink leading question numbers to a few pixels while prose priors corrupt digits (`28.` $\rightarrow$ `21.`, `25` $\rightarrow$ `as`, `30.` $\rightarrow$ `so-`, `31.` $\rightarrow$ `a.`). Probing the un-squashed leftmost prefix (`[0 : 2.2 × height]`) on flush-left lines recovered **`4/4`** of those leading question numbers cleanly (`28 . Data .`, `25 List c`, `30. Cont`, `31. K.`).
6. **Cross-Page Question Mapper (`question_mapper.py`):**
   - Tracks `active_question_id` across pages and out-of-order responses (`Q26 -> Q28 -> Q25 -> Q34 -> Q27 -> Q30`), filters OCR-noisy page footers (`2 ( total 3`, `3 1 total 3`), protects clean $\ge 3$-letter prose lines from bullet misreads in prefix probes, prevents subjective paragraphs from jumping backward into ignored MCQs, and builds `CharSpanMapping` back to image coordinates.

---

## Verified Experimental Findings & Test Results

### 1. SMHD Preprocessing Ablation (`experiments/eval_ocr.py`, `18` aligned validation lines, `num_beams=2`)
| Preprocessing Variant | CER | WER | Tech-Term Error Rate | Finding |
|---|---:|---:|---:|---|
| **`clahe` (grayscale)** | **0.0859** | **0.2500** | 0.0882 | Best overall recognition |
| `raw_gray` | 0.1002 | 0.2639 | 0.0882 | Slightly noisier contrast |
| `adaptive_binary` | 0.1146 | 0.3194 | 0.0882 | Hard binarization degrades TrOCR |

Observed domain-gap + confidence signal: pretrained TrOCR misread `"Monocot"` as `"Mono cat"` while line confidence dropped to `0.6473` (vs. `0.9996` on clean lines), motivating both Phase 5 confidence calibration and Phase 6 exam-domain fine-tuning.

### 2. Real End-to-End Mendeley Verification (`Student_1.pdf`)
- **Segmentation:** `24` clean line boxes on Page 2 (zero bleed-through ghosts), blank Page 4 skipped (`[4]`), and `16 / 16` lines matched on SMHD `0089.jpg`.
- **Question Extraction:** Detected all **`15 / 15` short-answer questions (`Q21`–`Q35`)** in page order; Page 3 re-verification confirmed `Q22` retains all `4` lines alongside `Q24`, `Q31`, `Q29`, `Q23`, `Q32`, `Q33`, and `Q35`.

### 3. Automated Test Suite
`pytest -v` passes **`21 / 21`** tests (`8.60s`) across Pydantic contracts (`test_schemas.py`), Phase 1 dataset audits (`test_phase1_audits.py`), ingestion/deskewing/ablation (`test_cv_ingestion_preprocess.py`), layout/segmentation/question mapping (`test_cv_layout_segmentation.py`), and TrOCR/pipeline integration (`test_cv_trocr_and_pipeline.py`).

---

## Setup & Common Commands

```powershell
# 1. Activate project virtual environment (Python 3.13 AMD64)
.\.venv\Scripts\Activate.ps1

# 2. Run the full unit & smoke test suite
.\.venv\Scripts\pytest.exe -v

# 3. Run Phase 1 dataset audits
.\.venv\Scripts\python.exe experiments\audit_mendeley.py
.\.venv\Scripts\python.exe experiments\audit_smhd.py
.\.venv\Scripts\python.exe experiments\fetch_hf_datasets.py

# 4. Run Phase 2 preprocessing ablation on SMHD validation lines
.\.venv\Scripts\python.exe experiments\eval_ocr.py --split val --max-pages 2 --num-beams 2

# 5. Export pre-cropped Mendeley validation lines for manual transcription (P1.3)
.\.venv\Scripts\python.exe experiments\export_mendeley_crops.py --split val --max-students 8
```

> **Windows ARM64 Note:** If downloading Hugging Face models stalls via `hf_xet`, set `$env:HF_HUB_DISABLE_XET='1'` before running download commands.

---

## Roadmap & Upcoming Phases

Track interactive tasks in [roadmap.html](roadmap.html):
- **Done:** Phase 0 (`P0.1`–`P0.4`), Phase 1 audits & template (`P1.2`, `P1.4`, `P1.5`, `SMHD-forms`), **Phase 2 (`P2.1`–`P2.8`)**.
- **Next:** **Phase 3 (`P3.1`–`P3.4`)** — Domain-safe text cleaner, Sentence-BERT evidence retrieval, DeBERTa NLI Cross-Encoder verification, and clean-text benchmarking on `SciEntsBank`, `MohlerASAG`, and `ASAG2024`.
- **Upcoming:** Phase 4 (Structured LLM + Deterministic Scoring Engine), Phase 5 (Confidence Calibration & OCR Error Propagation Study), Phase 6 (Colab GPU Fine-Tuning: TrOCR Model 2 & NLI), Phase 7 (FastAPI + React + Docker Web App), Phase 8 (Final Locked Evaluation & Thesis Deliverables).
