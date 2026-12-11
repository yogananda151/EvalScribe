# EvalScribe

**An Intelligent Framework for Automated Evaluation of Handwritten Theory Examination Answers**

An end-to-end, confidence-aware AI system that digitizes handwritten exam scripts, evaluates answers per faculty rubric criterion using semantic retrieval + NLI + structured LLM reasoning, computes marks deterministically in Python, and routes uncertain transcriptions or model disagreements to a faculty review workflow.

## Hardware & Compute Strategy (Hybrid)
- **Local Development (Snapdragon X Elite ARM64, 16 GB RAM, no CUDA):**
  - Uses `Python 3.13 (AMD64)` inside `.venv` for pre-built Windows wheel compatibility.
  - Runs OpenCV/PyMuPDF pipelines, Pydantic validation, deterministic rubric scoring, confidence calibration, small-sample inference checks, and the FastAPI/React web app.
- **Google Colab GPU (Free T4 16 GB VRAM):**
  - Runs batch TrOCR inference across full exam datasets and fine-tunes `TrOCR (Model 2)` and `DeBERTa NLI` in Phase 6.
- **LLM (Phase 4):** Configured via `.env` (API provider or Colab `Qwen2.5-7B-Instruct` endpoint).

## Setup (Phase 0)
```powershell
# Activate the project virtual environment
.\.venv\Scripts\Activate.ps1

# Run unit tests
pytest
```

## Project Progress
Track step-by-step progress in `roadmap.html`.
