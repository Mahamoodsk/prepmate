"""Feature engineering, deterministic policy, and quality scoring helpers (Phases 1.6-1.7).

Important design rule: we feed ~15 compact, interpretable features into regularized
tabular models (Ridge, RandomForest, GradientBoosting) rather than dumping raw
384-dim embeddings into tree models on a small dataset.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from ml_eval.schemas import (
    ConceptCoverageItem,
    MisconceptionFlag,
    NextMoveHint,
    Question,
    RelevanceLabel,
    RubricBreakdown,
)

STATUS_MULTIPLIER: dict[str, float] = {
    "covered": 1.0,
    "partial": 0.5,
    "missing": 0.0,
    "contradicted": -0.5,
}

# Full ML feature set (excludes filler_rate from technical score by design!)
FULL_SCORE_FEATURES: list[str] = [
    "rel_prob_relevant",
    "rel_prob_partial",
    "rel_prob_irrelevant",
    "sim_q",
    "sim_ref",
    "sim_first_q",
    "max_concept_sim",
    "weighted_coverage_ratio",
    "critical_covered_ratio",
    "contradicted_ratio",
    "mean_entailment",
    "mean_contradiction",
    "mean_nli_margin",
    "has_example",
    "log_word_count",
    "repetition_ratio",
    "is_idk",
]

# Subset for ablation: semantic bi-encoder WITHOUT NLI entailment/contradiction
NO_NLI_FEATURES: list[str] = [
    "rel_prob_relevant",
    "rel_prob_partial",
    "rel_prob_irrelevant",
    "sim_q",
    "sim_ref",
    "sim_first_q",
    "max_concept_sim",
    "has_example",
    "log_word_count",
    "repetition_ratio",
    "is_idk",
]

RELEVANCE_FEATURES: list[str] = [
    "sim_q",
    "sim_ref",
    "sim_first_q",
    "max_concept_sim",
    "mean_entailment",
    "mean_contradiction",
    "mean_nli_margin",
    "lexical_overlap_q",
    "lexical_overlap_ref",
    "log_word_count",
    "is_idk",
]


def compute_concept_aggregates(
    question: Question,
    concept_items: list[dict[str, Any]],
) -> dict[str, float]:
    """Compute weighted coverage, critical coverage, and contradiction ratios."""
    total_w = sum(c.weight for c in question.expected_concepts) or 1.0
    crit_concepts = [c for c in question.expected_concepts if c.is_critical]
    crit_w = sum(c.weight for c in crit_concepts) or total_w

    raw_earned = 0.0
    pos_earned = 0.0
    crit_covered = 0.0
    contradicted_w = 0.0
    ent_sum = 0.0
    con_sum = 0.0

    for c, item in zip(question.expected_concepts, concept_items, strict=True):
        st = str(item["status"])
        mult = STATUS_MULTIPLIER.get(st, 0.0)
        raw_earned += c.weight * mult
        if mult > 0:
            pos_earned += c.weight * mult
        if c.is_critical and st == "covered":
            crit_covered += c.weight
        if st == "contradicted":
            contradicted_w += c.weight
        ent_sum += float(item["entailment_prob"])
        con_sum += float(item["contradiction_prob"])

    n_c = max(len(question.expected_concepts), 1)
    mean_ent = ent_sum / n_c
    mean_con = con_sum / n_c
    return {
        "weighted_coverage_ratio": round(max(0.0, min(1.0, raw_earned / total_w)), 4),
        "positive_coverage_ratio": round(max(0.0, min(1.0, pos_earned / total_w)), 4),
        "critical_covered_ratio": round(max(0.0, min(1.0, crit_covered / crit_w)), 4),
        "contradicted_ratio": round(max(0.0, min(1.0, contradicted_w / total_w)), 4),
        "mean_entailment": round(mean_ent, 4),
        "mean_contradiction": round(mean_con, 4),
        "mean_nli_margin": round(mean_ent - mean_con, 4),
    }


def compute_rubric_breakdown(
    rel_label: RelevanceLabel,
    sim_first_q: float,
    weighted_cov_ratio: float,
    contradicted_ratio: float,
    has_example: bool,
    word_count: int,
    repetition_ratio: float,
    is_idk: bool,
) -> RubricBreakdown:
    """Deterministic RUBRIC_V1 breakdown aligned with docs/RUBRIC_V1.md."""
    if is_idk:
        return RubricBreakdown(relevance=0.0, concepts=0.0, depth=0.0, structure=2.0)

    if rel_label == "irrelevant":
        rel_pts = round(min(4.0, max(0.0, sim_first_q * 6.0)), 1)
    elif rel_label == "partial":
        rel_pts = round(min(10.0, max(5.0, 4.0 + sim_first_q * 6.0)), 1)
    else:
        rel_pts = round(min(15.0, max(9.0, 10.0 + sim_first_q * 5.0 - contradicted_ratio * 4.0)), 1)

    concept_pts = round(max(0.0, min(50.0, weighted_cov_ratio * 50.0)), 1)

    depth_pts = 0.0
    if rel_label == "relevant":
        depth_pts = 4.0 + weighted_cov_ratio * 11.0 + (4.5 if has_example else 0.0)
        if contradicted_ratio > 0.25:
            depth_pts *= 0.15
    elif rel_label == "partial":
        depth_pts = 2.0 + weighted_cov_ratio * 4.0
    depth_pts = round(max(0.0, min(20.0, depth_pts)), 1)

    if word_count <= 4:
        struct_pts = 2.0
    else:
        base_s = 14.0 if word_count >= 12 else 11.0
        base_s -= repetition_ratio * 6.0
        if rel_label == "irrelevant":
            base_s = min(base_s, 10.0)
        elif contradicted_ratio > 0.4:
            base_s = min(base_s, 10.0)
        struct_pts = round(max(2.0, min(15.0, base_s)), 1)

    return RubricBreakdown(
        relevance=rel_pts,
        concepts=concept_pts,
        depth=depth_pts,
        structure=struct_pts,
    )


def choose_next_move(
    question: Question,
    rel_label: RelevanceLabel,
    concept_items: list[ConceptCoverageItem],
    coverage_ratio: float,
    quality_score: float,
    follow_ups_asked: int = 0,
    max_follow_ups: int = 2,
) -> NextMoveHint:
    """Deterministic interviewer policy hint matching docs/ARCHITECTURE.md."""
    if follow_ups_asked >= max_follow_ups:
        return NextMoveHint(action="advance", target_concept_id=None)

    if rel_label == "irrelevant":
        first_crit = next((c.id for c in question.expected_concepts if c.is_critical), None)
        return NextMoveHint(action="scaffold", target_concept_id=first_crit)

    crit_ids = {c.id for c in question.expected_concepts if c.is_critical}
    contradicted_crit = next(
        (
            ci.concept_id
            for ci in concept_items
            if ci.status == "contradicted" and ci.concept_id in crit_ids
        ),
        None,
    )
    if contradicted_crit is not None:
        return NextMoveHint(action="clarify", target_concept_id=contradicted_crit)

    missing_crit = next(
        (
            ci.concept_id
            for ci in concept_items
            if ci.status in {"missing", "partial"} and ci.concept_id in crit_ids
        ),
        None,
    )
    if coverage_ratio < 0.78 and missing_crit is not None:
        return NextMoveHint(action="clarify", target_concept_id=missing_crit)

    if coverage_ratio >= 0.80 and quality_score >= 78.0:
        return NextMoveHint(action="deepen", target_concept_id=None)

    return NextMoveHint(action="advance", target_concept_id=None)


def extract_misconception_flags(
    concept_items: list[ConceptCoverageItem],
) -> list[MisconceptionFlag]:
    return [
        MisconceptionFlag(concept_id=ci.concept_id, reason="contradicted")
        for ci in concept_items
        if ci.status == "contradicted"
    ]


def build_relevance_candidates(seed: int = 42) -> dict[str, Pipeline]:
    return {
        "logistic_regression": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0, max_iter=1000, class_weight="balanced", random_state=seed
                    ),
                ),
            ]
        ),
        "calibrated_linear_svm": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=0.5, class_weight="balanced", random_state=seed, max_iter=2000),
                        cv=3,
                    ),
                ),
            ]
        ),
    }


def build_score_candidates(seed: int = 42) -> dict[str, Any]:
    """Regularized tabular regressors sized deliberately for ~175-500 training rows."""
    return {
        "ridge": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("reg", Ridge(alpha=5.0)),
            ]
        ),
        "random_forest": RandomForestRegressor(
            n_estimators=200,
            max_depth=4,
            min_samples_leaf=4,
            random_state=seed,
        ),
        "gradient_boosting": GradientBoostingRegressor(
            n_estimators=80,
            learning_rate=0.06,
            max_depth=2,
            min_samples_leaf=5,
            subsample=0.85,
            random_state=seed,
        ),
    }


def compute_linear_contributions(
    ridge_pipeline: Pipeline,
    x_row: np.ndarray,
    feature_names: list[str],
) -> list[tuple[str, float]]:
    """Exact per-feature contributions for a fitted StandardScaler+Ridge pipeline."""
    scaler: StandardScaler = ridge_pipeline.named_steps["scaler"]
    reg: Ridge = ridge_pipeline.named_steps["reg"]
    z = scaler.transform(x_row.reshape(1, -1))[0]
    contribs = [
        (name, round(float(c * val), 2))
        for name, c, val in zip(feature_names, reg.coef_, z, strict=True)
    ]
    contribs.sort(key=lambda item: abs(item[1]), reverse=True)
    return contribs
