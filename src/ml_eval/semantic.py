"""Compact bi-encoder semantic similarity & clause-level retrieval (Phase 1.5).

Uses `sentence-transformers/all-MiniLM-L6-v2` (~80-90 MB weights, 384-dim) so it
fits comfortably inside an 8 GB RAM CPU-only laptop.

Key engineering detail:
Long sentences or unpunctuated speech transcripts often pack two contrasting claims
together (e.g., "tuples are mutable whereas lists are immutable"). Splitting gently
into atomic clauses before retrieval lets both MiniLM and the NLI cross-encoder
inspect each claim independently instead of averaging opposing facts together.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

import numpy as np

DEFAULT_BI_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"

# Gentle clause delimiters that split contrastive claims without shredding short phrases.
CLAUSE_SPLIT_PATTERN = re.compile(
    r"(?<=[.!?])\s+|;\s*|\b(?:whereas|while|however|but|instead(?!\s+of\b))\b"
    r"|(?:\s+--\s+|\s+—\s+)",
    re.IGNORECASE,
)


CLAUSE_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "in", "on", "at",
        "to", "of", "for", "with", "by", "as", "or", "and", "that", "this", "it",
        "its", "when", "which", "from", "into", "than", "can", "may", "will",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9_]+", (text or "").lower())
        if len(tok) >= 2 and tok not in CLAUSE_STOPWORDS
    }


def split_into_clauses(
    text: str,
    min_words: int = 3,
    include_comma_subclauses: bool = True,
) -> list[str]:
    """Split an answer into short self-contained clauses for fine-grained NLI."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return []
    raw_parts = [p.strip(" ,;:-") for p in CLAUSE_SPLIT_PATTERN.split(cleaned)]
    clauses: list[str] = []
    seen: set[str] = set()
    for p in raw_parts:
        if len(p.split()) >= min_words and p not in seen:
            clauses.append(p)
            seen.add(p)
        # Preserve atomic slices inside dense comma enumerations (e.g., RANK/DENSE_RANK lists)
        if include_comma_subclauses and len(p.split()) >= 14 and "," in p:
            for sub in re.split(r",\s*(?:and\s+)?", p):
                sub_clean = sub.strip(" ,;:-")
                if len(sub_clean.split()) >= 4 and sub_clean not in seen:
                    clauses.append(sub_clean)
                    seen.add(sub_clean)
    return clauses if clauses else [cleaned]


def cosine_sim_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Row-wise cosine similarity assuming L2-normalized embeddings."""
    return np.asarray(a @ b.T, dtype=np.float32)


@lru_cache(maxsize=2)
def _load_sentence_transformer(model_name: str) -> Any:
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(model_name, device="cpu")


class SemanticSimilarityModel:
    """Lightweight CPU bi-encoder wrapper with normalized embeddings."""

    def __init__(self, model_name: str = DEFAULT_BI_ENCODER) -> None:
        self.model_name = model_name
        self._model = _load_sentence_transformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        embs = self._model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(embs, dtype=np.float32)

    def score_pair_and_concepts(
        self,
        question_text: str,
        reference_text: str,
        concept_texts: list[str],
        answer_text: str,
        answer_sentences: list[str] | None = None,
        hybrid_rerank_weight: float = 0.15,
    ) -> dict[str, Any]:
        """Compute Q-A, Ref-A, first-sentence-Q, and per-concept clause retrieval."""
        clauses = split_into_clauses(answer_text)
        if not clauses:
            clauses = [answer_text] if answer_text else [""]

        first_sent = answer_sentences[0] if answer_sentences else clauses[0]
        batch = [question_text, reference_text, answer_text, first_sent] + concept_texts + clauses
        embs = self.encode(batch)

        e_q = embs[0:1]
        e_r = embs[1:2]
        e_a = embs[2:3]
        e_first = embs[3:4]
        n_c = len(concept_texts)
        e_concepts = embs[4 : 4 + n_c]
        e_clauses = embs[4 + n_c :]

        sim_q = float(cosine_sim_matrix(e_q, e_a)[0, 0])
        sim_ref = float(cosine_sim_matrix(e_r, e_a)[0, 0])
        sim_first_q = float(cosine_sim_matrix(e_q, e_first)[0, 0])

        per_concept: list[dict[str, Any]] = []
        if n_c > 0:
            c_clause_sim = cosine_sim_matrix(e_concepts, e_clauses)
            c_full_sim = cosine_sim_matrix(e_concepts, e_a)[:, 0]
            concept_toks = [_content_tokens(ct) for ct in concept_texts]
            clause_toks = [_content_tokens(cl) for cl in clauses]
            for idx in range(n_c):
                row_sims = c_clause_sim[idx]
                c_tok = concept_toks[idx]
                if hybrid_rerank_weight > 0.0 and c_tok:
                    rank_scores = np.asarray(
                        [
                            float(row_sims[j])
                            + hybrid_rerank_weight * (len(c_tok & clause_toks[j]) / len(c_tok))
                            for j in range(len(clauses))
                        ],
                        dtype=np.float32,
                    )
                else:
                    rank_scores = row_sims
                top_order = np.argsort(-rank_scores)[: min(3, len(clauses))]
                # Keep `sim` strictly raw bi-encoder cosine similarity for downstream ML features.
                top_clauses = [
                    {"text": clauses[int(j)], "sim": round(float(row_sims[int(j)]), 4)}
                    for j in top_order
                ]
                per_concept.append(
                    {
                        "max_sim": round(max(float(row_sims.max()), float(c_full_sim[idx])), 4),
                        "top_clauses": top_clauses,
                    }
                )

        max_c_sim = max((item["max_sim"] for item in per_concept), default=0.0)
        return {
            "sim_q": round(sim_q, 4),
            "sim_ref": round(sim_ref, 4),
            "sim_first_q": round(sim_first_q, 4),
            "max_concept_sim": round(max_c_sim, 4),
            "per_concept": per_concept,
        }
