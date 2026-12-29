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

    entailment_covered: float = 0.60
    entailment_partial: float = 0.25
    contradiction_flag: float = 0.50
    min_sim_for_nli_partial: float = 0.50
    min_sim_for_contradiction: float = 0.30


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
        and contradiction_prob >= entailment_prob - 0.10
        and max_sim >= thresholds.min_sim_for_contradiction
    ):
        return "contradicted"
    if entailment_prob >= thresholds.entailment_covered:
        return "covered"
    if entailment_prob >= thresholds.entailment_partial and max_sim >= 0.30:
        return "partial"
    if max_sim >= thresholds.min_sim_for_nli_partial and contradiction_prob < 0.35:
        return "partial"
    return "missing"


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
        """Check each expected concept against its single best-matching atomic clause.

        Crucial bug fix from v1.0 error analysis: NEVER mix max(entailment) from one
        clause with max(contradiction) from a *different* clause (otherwise "lists are
        mutable" falsely contradicts "tuples are immutable" inside a correct answer).
        """
        pairs: list[tuple[str, str]] = []
        chosen_clauses: list[tuple[str, float]] = []

        fallback_text = (full_answer_text or "").strip()
        for concept_text, retrieval in zip(concept_texts, per_concept_retrieval, strict=True):
            top = retrieval["top_clauses"]
            if top:
                premise = str(top[0]["text"]).strip() or fallback_text
                sim = float(top[0]["sim"])
            else:
                premise = fallback_text
                sim = float(retrieval["max_sim"])
            pairs.append((premise, concept_text))
            chosen_clauses.append((premise, sim))

        scored = self.score_concept_batches(pairs)
        results: list[dict[str, Any]] = []
        for row_prob, (premise, sim), retrieval in zip(
            scored, chosen_clauses, per_concept_retrieval, strict=True
        ):
            ent = float(row_prob["entailment"])
            con = float(row_prob["contradiction"])
            max_sim = max(sim, float(retrieval["max_sim"]))
            status = classify_concept_from_probs(
                entailment_prob=ent,
                contradiction_prob=con,
                max_sim=max_sim,
                thresholds=thresholds,
            )
            results.append(
                {
                    "status": status,
                    "entailment_prob": round(ent, 4),
                    "contradiction_prob": round(con, 4),
                    "max_sim": round(max_sim, 4),
                    "evidence_span": premise[:180],
                }
            )
        return results
