"""Phase 3 (P3.2): Sentence-BERT semantic evidence retriever linking criteria to line bboxes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from exam_eval.schemas import EvidenceMatch, QuestionRubric
from .cleaner import CleanedAnswer, CleanedSentence


@dataclass
class RetrieverConfig:
    """Configuration for dense bi-encoder evidence retrieval."""

    model_id: str = "BAAI/bge-base-en-v1.5"
    top_k_sentences: int = 3
    min_similarity_threshold: float = 0.25
    device: str = "auto"
    query_prefix: str = ""


class SemanticRetriever:
    """Retrieves candidate student-answer sentences for each rubric criterion."""

    def __init__(
        self,
        config: RetrieverConfig | None = None,
        model: Any = None,
    ) -> None:
        self.config = config or RetrieverConfig()
        self._model = model

    def load(self) -> None:
        """Lazy-load SentenceTransformer model (offline cache first)."""
        if self._model is not None:
            return
        import torch
        from sentence_transformers import SentenceTransformer

        device = self.config.device
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"

        try:
            self._model = SentenceTransformer(
                self.config.model_id, device=device, local_files_only=True
            )
        except Exception:
            self._model = SentenceTransformer(self.config.model_id, device=device)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Encode strings into L2-normalized dense embeddings."""
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        self.load()
        vecs = self._model.encode(
            list(texts),
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        vecs = np.asarray(vecs, dtype=np.float32)
        # Ensure L2 normalization even for custom stub embedders
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return vecs / norms

    def retrieve_for_question(
        self,
        cleaned_answer: CleanedAnswer,
        rubric: QuestionRubric,
    ) -> dict[str, list[EvidenceMatch]]:
        """Rank student sentences per rubric criterion via cosine similarity."""
        results: dict[str, list[EvidenceMatch]] = {}
        sents = cleaned_answer.sentences
        if not sents:
            return {c.criterion_id: [] for c in rubric.criteria}

        sent_texts = [s.text for s in sents]
        crit_texts = [f"{self.config.query_prefix}{c.description}" for c in rubric.criteria]

        sent_vecs = self.encode(sent_texts)
        crit_vecs = self.encode(crit_texts)
        # Cosine similarity matrix: [num_criteria, num_sentences]
        sim_matrix = np.clip(crit_vecs @ sent_vecs.T, -1.0, 1.0)

        top_k = max(1, self.config.top_k_sentences)
        for c_idx, criterion in enumerate(rubric.criteria):
            scores = sim_matrix[c_idx]
            ranked_indices = np.argsort(-scores)

            matches: list[EvidenceMatch] = []
            for s_idx in ranked_indices[:top_k]:
                score = float(scores[int(s_idx)])
                if score < self.config.min_similarity_threshold and matches:
                    continue
                sent_obj = sents[int(s_idx)]
                matches.append(
                    EvidenceMatch(
                        line_id=sent_obj.line_id,
                        page_number=sent_obj.page_number,
                        bbox=sent_obj.bbox,
                        sentence_text=sent_obj.text,
                        similarity_score=score,
                    )
                )

            # Guarantee at least top-1 match if answer has sentences
            if not matches and len(ranked_indices) > 0:
                best_idx = int(ranked_indices[0])
                sent_obj = sents[best_idx]
                matches.append(
                    EvidenceMatch(
                        line_id=sent_obj.line_id,
                        page_number=sent_obj.page_number,
                        bbox=sent_obj.bbox,
                        sentence_text=sent_obj.text,
                        similarity_score=float(scores[best_idx]),
                    )
                )

            results[criterion.criterion_id] = matches
        return results


def build_context_window(
    sentences: Sequence[CleanedSentence],
    anchor_sentence_text: str,
    window_size: int = 2,
) -> str:
    """Expand a retrieved evidence sentence into a contiguous window to preserve coreference."""
    if not sentences:
        return anchor_sentence_text
    if len(sentences) <= window_size:
        return " ".join(s.text for s in sentences)

    anchor_idx = 0
    for idx, sent in enumerate(sentences):
        if sent.text == anchor_sentence_text:
            anchor_idx = idx
            break

    half = max(0, (window_size - 1) // 2)
    start = max(0, anchor_idx - half)
    end = start + window_size
    if end > len(sentences):
        end = len(sentences)
        start = max(0, end - window_size)

    return " ".join(s.text for s in sentences[start:end])
