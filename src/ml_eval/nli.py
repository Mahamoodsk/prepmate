"""Compact NLI Cross-Encoder for concept entailment & contradiction detection (Phase 1.5).

Why NLI cross-encoders?
Bi-encoders (`all-MiniLM-L6-v2`) compare independent vectors, so "tuples are mutable"
and "tuples are immutable" look nearly identical in cosine space. An NLI cross-encoder
reads (premise=candidate_clause, hypothesis=expected_concept) *jointly* via attention,
predicting probabilities for {entailment, neutral, contradiction}.

Critical bug prevention:
Different HuggingFace NLI checkpoints store label indices in different orders
(e.g., [contradiction, entailment, neutral] vs [contradiction, neutral, entailment]).
We ALWAYS inspect `model.config.id2label` dynamically rather than hardcoding indices.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np

from ml_eval.schemas import ConceptStatus

# Compact RoBERTa-base NLI cross-encoder: tested ~1.07 GB peak RSS on CPU
# (safe for 8 GB RAM laptops), avoids DeBERTa-v2's @torch.jit.script issue,
# and outperformed nli-MiniLM2-L6-H768 on train-only separation & FP rate.
DEFAULT_NLI_MODEL = "cross-encoder/nli-roberta-base"


@dataclass(frozen=True)
class NLIThresholds:
    """Calibrated decision thresholds (tuned strictly on train/val, never test)."""

    entailment_covered: float = 0.45
    entailment_partial: float = 0.15
    contradiction_flag: float = 0.85
    min_sim_for_nli_partial: float = 0.52
    min_sim_for_contradiction: float = 0.45
    contradiction_margin: float = 0.15
    top_k_clauses: int = 3
    top_k_sim_band: float = 0.20


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str) -> tuple[Any, dict[str, int]]:
    from sentence_transformers import CrossEncoder

    model = CrossEncoder(model_name, device="cpu")
    id2label = getattr(model.model.config, "id2label", None) or {}
    label_map: dict[str, int] = {}
    for idx, label in id2label.items():
        norm = str(label).strip().lower()
        if "contradict" in norm:
            label_map["contradiction"] = int(idx)
        elif "entail" in norm:
            label_map["entailment"] = int(idx)
        elif "neutral" in norm:
            label_map["neutral"] = int(idx)

    if set(label_map.keys()) != {"contradiction", "entailment", "neutral"}:
        raise ValueError(
            f"Could not resolve standard NLI labels from {model_name} id2label={id2label}"
        )
    return model, label_map


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=-1, keepdims=True)


def classify_concept_from_probs(
    entailment_prob: float,
    contradiction_prob: float,
    max_sim: float,
    thresholds: NLIThresholds = NLIThresholds(),
) -> ConceptStatus:
    """Map calibrated NLI probabilities + retrieval similarity to a ConceptStatus.

    Contradiction takes priority when strong so swapped-entity/inverted-logic
    claims are flagged instead of masked by unrelated high-overlap clauses.
    """
    if (
        contradiction_prob >= thresholds.contradiction_flag
        and contradiction_prob >= entailment_prob + thresholds.contradiction_margin
        and max_sim >= thresholds.min_sim_for_contradiction
    ):
        return "contradicted"
    if entailment_prob >= thresholds.entailment_covered:
        return "covered"
    if entailment_prob >= thresholds.entailment_partial and max_sim >= 0.30:
        return "partial"
    if max_sim >= thresholds.min_sim_for_nli_partial and contradiction_prob < 0.45:
        return "partial"
    return "missing"


def select_concept_from_clauses(
    clause_scores: list[dict[str, Any]],
    retrieval_max_sim: float,
    thresholds: NLIThresholds = NLIThresholds(),
) -> dict[str, Any]:
    """Select evidence across bounded top-k atomic clauses without mixing claims across clauses.

    1. Only inspect secondary clauses within `top_k_sim_band` of the highest clause similarity
       so low-similarity unrelated text cannot override a high-similarity contradiction.
    2. Prefer any uncontradicted clause in the band that clearly entails (`covered`) to avoid
       adjacent-contrast traps (e.g., an INNER JOIN sentence ahead of a LEFT JOIN sentence).
    3. Otherwise evaluate contradiction strictly on the primary aligned clause (`clause_scores[0]`).
    4. Finally fall back to any uncontradicted partial match or `missing`.
    """
    candidates = clause_scores[: max(1, thresholds.top_k_clauses)]
    primary = candidates[0]
    best_clause_sim = max(float(cl["sim"]) for cl in candidates)
    overall_max_sim = max(best_clause_sim, float(retrieval_max_sim))

    close_clauses = [
        cl
        for idx, cl in enumerate(candidates)
        if idx == 0 or float(cl["sim"]) >= best_clause_sim - thresholds.top_k_sim_band
    ]

    covered = max(
        (
            cl
            for cl in close_clauses
            if float(cl["entailment"]) >= thresholds.entailment_covered
            and float(cl["contradiction"]) < thresholds.contradiction_flag
        ),
        key=lambda cl: float(cl["entailment"]),
        default=None,
    )
    if covered is not None:
        return {
            "status": "covered",
            "entailment_prob": round(float(covered["entailment"]), 4),
            "contradiction_prob": round(float(covered["contradiction"]), 4),
            "max_sim": round(overall_max_sim, 4),
            "evidence_span": str(covered["text"])[:180],
        }

    p_ent = float(primary["entailment"])
    p_con = float(primary["contradiction"])
    p_sim = max(float(primary["sim"]), float(retrieval_max_sim))
    if (
        p_con >= thresholds.contradiction_flag
        and p_con >= p_ent + thresholds.contradiction_margin
        and p_sim >= thresholds.min_sim_for_contradiction
    ):
        return {
            "status": "contradicted",
            "entailment_prob": round(p_ent, 4),
            "contradiction_prob": round(p_con, 4),
            "max_sim": round(overall_max_sim, 4),
            "evidence_span": str(primary["text"])[:180],
        }

    partial = max(
        (
            cl
            for cl in close_clauses
            if float(cl["entailment"]) >= thresholds.entailment_partial
            and max(float(cl["sim"]), float(retrieval_max_sim)) >= 0.30
            and float(cl["contradiction"]) < thresholds.contradiction_flag
        ),
        key=lambda cl: float(cl["entailment"]),
        default=None,
    )
    if partial is not None:
        return {
            "status": "partial",
            "entailment_prob": round(float(partial["entailment"]), 4),
            "contradiction_prob": round(float(partial["contradiction"]), 4),
            "max_sim": round(overall_max_sim, 4),
            "evidence_span": str(partial["text"])[:180],
        }

    if overall_max_sim >= thresholds.min_sim_for_nli_partial and p_con < 0.45:
        return {
            "status": "partial",
            "entailment_prob": round(p_ent, 4),
            "contradiction_prob": round(p_con, 4),
            "max_sim": round(overall_max_sim, 4),
            "evidence_span": str(primary["text"])[:180],
        }

    return {
        "status": "missing",
        "entailment_prob": round(p_ent, 4),
        "contradiction_prob": round(p_con, 4),
        "max_sim": round(overall_max_sim, 4),
        "evidence_span": str(primary["text"])[:180],
    }


class NLIConceptVerifier:
    """Batched CPU NLI verifier checking retrieved answer clauses against concepts."""

    def __init__(self, model_name: str = DEFAULT_NLI_MODEL) -> None:
        self.model_name = model_name
        self._model, self._label_map = _load_cross_encoder(model_name)

    def score_concept_batches(
        self,
        pairs_with_meta: list[tuple[str, str]],
    ) -> list[dict[str, float]]:
        """Score (premise, hypothesis) pairs and return normalized NLI probabilities."""
        if not pairs_with_meta:
            return []
        raw_logits = np.asarray(
            self._model.predict(pairs_with_meta, batch_size=32, show_progress_bar=False),
            dtype=np.float32,
        )
        if raw_logits.ndim == 1:
            raw_logits = raw_logits[np.newaxis, :]
        probs = _softmax(raw_logits)

        c_idx = self._label_map["contradiction"]
        e_idx = self._label_map["entailment"]
        n_idx = self._label_map["neutral"]
        return [
            {
                "contradiction": round(float(row[c_idx]), 4),
                "entailment": round(float(row[e_idx]), 4),
                "neutral": round(float(row[n_idx]), 4),
            }
            for row in probs
        ]

    def verify_concepts(
        self,
        concept_texts: list[str],
        full_answer_text: str,
        per_concept_retrieval: list[dict[str, Any]],
        thresholds: NLIThresholds = NLIThresholds(),
    ) -> list[dict[str, Any]]:
        """Check each concept across up to `top_k_clauses` retrieved atomic clauses."""
        pairs: list[tuple[str, str]] = []
        grouped_clauses: list[list[tuple[str, float]]] = []

        fallback_text = (full_answer_text or "").strip()
        k = max(1, thresholds.top_k_clauses)
        for concept_text, retrieval in zip(concept_texts, per_concept_retrieval, strict=True):
            top = retrieval["top_clauses"][:k]
            if top:
                cands = [
                    (str(cl["text"]).strip() or fallback_text, float(cl["sim"])) for cl in top
                ]
            else:
                cands = [(fallback_text, float(retrieval["max_sim"]))]
            grouped_clauses.append(cands)
            for premise, _ in cands:
                pairs.append((premise, concept_text))

        scored = self.score_concept_batches(pairs)
        results: list[dict[str, Any]] = []
        pos = 0
        for cands, retrieval in zip(grouped_clauses, per_concept_retrieval, strict=True):
            clause_scores: list[dict[str, Any]] = []
            for premise, sim in cands:
                prob = scored[pos]
                pos += 1
                clause_scores.append(
                    {
                        "text": premise,
                        "sim": round(sim, 4),
                        "entailment": float(prob["entailment"]),
                        "contradiction": float(prob["contradiction"]),
                        "neutral": float(prob["neutral"]),
                    }
                )
            selected = select_concept_from_clauses(
                clause_scores=clause_scores,
                retrieval_max_sim=float(retrieval["max_sim"]),
                thresholds=thresholds,
            )
            selected["clause_nli"] = [
                {
                    "text": cl["text"][:180],
                    "sim": cl["sim"],
                    "entailment": cl["entailment"],
                    "contradiction": cl["contradiction"],
                }
                for cl in clause_scores
            ]
            results.append(selected)
        return results
