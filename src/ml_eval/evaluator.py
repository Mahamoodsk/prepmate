"""Packaged stateless ML Evaluation Engine (Phase 1.8).

Loads serialized Phase 1.6-1.7 artifacts from `artifacts/v1/` plus the compact
CPU bi-encoder and NLI cross-encoder once, then exposes a single clean method:

    evaluator.evaluate(question, candidate_answer) -> EvaluationSignal

No LLM calls are made anywhere inside this module.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from ml_eval.nli import NLIConceptVerifier, NLIThresholds
from ml_eval.preprocess import preprocess_text
from ml_eval.schemas import (
    ConceptCoverageItem,
    EvaluationSignal,
    QualityScoreResult,
    Question,
    RelevanceLabel,
    RelevanceResult,
    SemanticSimilarityResult,
)
from ml_eval.scoring import (
    FULL_SCORE_FEATURES,
    RELEVANCE_FEATURES,
    choose_next_move,
    compute_concept_aggregates,
    compute_rubric_breakdown,
    extract_misconception_flags,
)
from ml_eval.semantic import SemanticSimilarityModel
from ml_eval.structure import build_structure_indicators

DEFAULT_ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifacts" / "v1"


def _token_overlap(target_tokens: set[str], answer_tokens: set[str]) -> float:
    if not target_tokens:
        return 0.0
    return len(target_tokens & answer_tokens) / len(target_tokens)


class PrepMateEvaluator:
    """Stateless, deterministic answer evaluator emitting EvaluationSignal contracts."""

    def __init__(self, artifact_dir: Path = DEFAULT_ARTIFACT_DIR) -> None:
        self.artifact_dir = Path(artifact_dir)
        meta_path = self.artifact_dir / "metadata.json"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"Missing Stage 1 artifacts at {self.artifact_dir}. "
                "Run scripts/train_stage1.py first."
            )
        self.meta: dict[str, Any] = json.loads(meta_path.read_text(encoding="utf-8"))
        self.model_version: str = self.meta["model_version"]
        self.thresholds = NLIThresholds(**self.meta["nli_thresholds"])
        self.uncertainty_band: float = float(self.meta["uncertainty_band_mae"])
        self.rel_classes: list[RelevanceLabel] = list(self.meta["relevance_classes"])

        self.relevance_clf = joblib.load(self.artifact_dir / "relevance_clf.joblib")
        self.score_reg = joblib.load(self.artifact_dir / "score_reg.joblib")

        self.semantic = SemanticSimilarityModel(self.meta["bi_encoder_model"])
        self.nli = NLIConceptVerifier(self.meta["nli_model"])

    def evaluate(
        self,
        question: Question,
        candidate_answer: str,
        follow_ups_asked: int = 0,
    ) -> EvaluationSignal:
        q_prep = preprocess_text(question.question_text)
        r_prep = preprocess_text(question.reference_answer)
        a_prep = preprocess_text(candidate_answer)

        concept_texts = [c.text for c in question.expected_concepts]
        sem = self.semantic.score_pair_and_concepts(
            question_text=q_prep.transformer_text,
            reference_text=r_prep.transformer_text,
            concept_texts=concept_texts,
            answer_text=a_prep.transformer_text,
            answer_sentences=a_prep.sentences,
        )
        nli_results = self.nli.verify_concepts(
            concept_texts=concept_texts,
            full_answer_text=a_prep.transformer_text,
            per_concept_retrieval=sem["per_concept"],
            thresholds=self.thresholds,
        )
        agg = compute_concept_aggregates(question, nli_results)

        a_tok = set(a_prep.lexical_tokens)
        overlap_q = _token_overlap(set(q_prep.lexical_tokens), a_tok)
        overlap_ref = _token_overlap(set(r_prep.lexical_tokens), a_tok)

        feat_map: dict[str, float] = {
            "sim_q": float(sem["sim_q"]),
            "sim_ref": float(sem["sim_ref"]),
            "sim_first_q": float(sem["sim_first_q"]),
            "max_concept_sim": float(sem["max_concept_sim"]),
            "mean_entailment": agg["mean_entailment"],
            "mean_contradiction": agg["mean_contradiction"],
            "mean_nli_margin": agg["mean_nli_margin"],
            "lexical_overlap_q": overlap_q,
            "lexical_overlap_ref": overlap_ref,
            "log_word_count": float(np.log1p(a_prep.word_count)),
            "is_idk": float(a_prep.is_idk_response),
        }

        x_rel = np.asarray([[feat_map[name] for name in RELEVANCE_FEATURES]], dtype=float)
        probs_arr = self.relevance_clf.predict_proba(x_rel)[0]
        # Align probabilities against classifier's actual class order
        clf_classes = list(self.relevance_clf.classes_)
        prob_dict: dict[RelevanceLabel, float] = {
            lbl: round(float(probs_arr[clf_classes.index(lbl)]), 4) for lbl in self.rel_classes
        }
        rel_label: RelevanceLabel = max(prob_dict, key=lambda k: prob_dict[k])
        if a_prep.is_idk_response:
            rel_label = "irrelevant"
            prob_dict = {"relevant": 0.01, "partial": 0.04, "irrelevant": 0.95}

        concept_items = [
            ConceptCoverageItem(
                concept_id=c.id,
                status=res["status"],
                entailment_prob=res["entailment_prob"],
                contradiction_prob=res["contradiction_prob"],
                evidence_span=res["evidence_span"],
            )
            for c, res in zip(question.expected_concepts, nli_results, strict=True)
        ]

        structure = build_structure_indicators(
            prep=a_prep,
            addresses_question=(rel_label == "relevant"),
        )

        score_feat_map = {
            **feat_map,
            "rel_prob_relevant": prob_dict["relevant"],
            "rel_prob_partial": prob_dict["partial"],
            "rel_prob_irrelevant": prob_dict["irrelevant"],
            "weighted_coverage_ratio": agg["weighted_coverage_ratio"],
            "critical_covered_ratio": agg["critical_covered_ratio"],
            "contradicted_ratio": agg["contradicted_ratio"],
            "has_example": float(structure.has_example),
            "repetition_ratio": structure.repetition_ratio,
        }
        x_score = np.asarray([[score_feat_map[name] for name in FULL_SCORE_FEATURES]], dtype=float)
        raw_score = float(np.clip(self.score_reg.predict(x_score)[0], 0.0, 100.0))
        if a_prep.is_idk_response:
            raw_score = min(raw_score, 5.0)
        final_score = round(raw_score, 1)

        breakdown = compute_rubric_breakdown(
            rel_label=rel_label,
            sim_first_q=float(sem["sim_first_q"]),
            weighted_cov_ratio=agg["weighted_coverage_ratio"],
            contradicted_ratio=agg["contradicted_ratio"],
            has_example=structure.has_example,
            word_count=a_prep.word_count,
            repetition_ratio=structure.repetition_ratio,
            is_idk=a_prep.is_idk_response,
        )
        hint = choose_next_move(
            question=question,
            rel_label=rel_label,
            concept_items=concept_items,
            coverage_ratio=agg["weighted_coverage_ratio"],
            quality_score=final_score,
            follow_ups_asked=follow_ups_asked,
        )

        return EvaluationSignal(
            model_version=self.model_version,
            relevance=RelevanceResult(label=rel_label, probs=prob_dict),
            semantic_similarity=SemanticSimilarityResult(
                reference_sim=float(sem["sim_ref"]),
                max_concept_sim=float(sem["max_concept_sim"]),
            ),
            concept_coverage=concept_items,
            coverage_ratio=agg["weighted_coverage_ratio"],
            misconception_flags=extract_misconception_flags(concept_items),
            structure_indicators=structure,
            quality_score=QualityScoreResult(
                score=final_score,
                uncertainty_band=self.uncertainty_band,
                breakdown=breakdown,
            ),
            next_move_hint=hint,
        )
