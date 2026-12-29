"""Unit tests verifying PrepMate dataset and EvaluationSignal contracts."""

import pytest
from pydantic import ValidationError

from ml_eval.schemas import (
    ConceptCoverageItem,
    EvaluationSignal,
    ExpectedConcept,
    LabeledAnswer,
    NextMoveHint,
    QualityScoreResult,
    Question,
    RelevanceResult,
    RubricBreakdown,
    SemanticSimilarityResult,
    StructureIndicators,
)


def _sample_question() -> Question:
    return Question(
        question_id="ds_ml_001",
        role="data_scientist",
        topic="machine_learning",
        difficulty="easy",
        question_text="What is overfitting in machine learning?",
        reference_answer=(
            "Overfitting occurs when a model memorizes training noise, achieving high training "
            "accuracy but poor generalization on unseen data. Regularization or more data helps."
        ),
        expected_concepts=[
            ExpectedConcept(id="c1", text="Model fits training data/noise too closely"),
            ExpectedConcept(id="c2", text="Performs poorly on unseen test data"),
            ExpectedConcept(id="c3", text="Mitigated by regularization or cross-validation"),
        ],
    )


def test_valid_question_passes() -> None:
    q = _sample_question()
    assert q.role == "data_scientist"
    assert len(q.expected_concepts) == 3


def test_duplicate_concept_ids_rejected() -> None:
    with pytest.raises(ValidationError, match="Duplicate concept IDs"):
        Question(
            question_id="ds_ml_002",
            role="data_scientist",
            topic="machine_learning",
            difficulty="easy",
            question_text="What is underfitting in machine learning?",
            reference_answer="Underfitting happens when a model is too simple for the data.",
            expected_concepts=[
                ExpectedConcept(id="c1", text="Model is too simple to capture patterns"),
                ExpectedConcept(id="c1", text="High error on both train and test sets"),
            ],
        )


def test_labeled_answer_rubric_mismatch_rejected() -> None:
    with pytest.raises(ValidationError, match="does not match"):
        LabeledAnswer(
            answer_id="ds_ml_001_a01",
            question_id="ds_ml_001",
            candidate_answer="It memorizes training data and fails on new data.",
            archetype="partial",
            source_type="human",
            relevance_label="relevant",
            concept_labels={"c1": "covered", "c2": "covered", "c3": "missing"},
            quality_score=90.0,
            rubric_breakdown=RubricBreakdown(relevance=14, concepts=35, depth=8, structure=12),
            annotator_id="author",
        )


def test_noisy_stt_requires_twin_of_id() -> None:
    with pytest.raises(ValidationError, match="twin_of_id is required"):
        LabeledAnswer(
            answer_id="ds_ml_001_a08",
            question_id="ds_ml_001",
            candidate_answer="um basically it memorizes train data and fails on unseen data",
            archetype="noisy_stt_twin",
            source_type="noisy_stt",
            relevance_label="relevant",
            concept_labels={"c1": "covered", "c2": "covered", "c3": "missing"},
            quality_score=69.0,
            rubric_breakdown=RubricBreakdown(relevance=14, concepts=35, depth=8, structure=12),
            annotator_id="author",
        )


def test_valid_noisy_stt_twin_passes() -> None:
    ans = LabeledAnswer(
        answer_id="ds_ml_001_a08",
        question_id="ds_ml_001",
        candidate_answer="um basically it memorizes train data and fails on unseen data",
        archetype="noisy_stt_twin",
        source_type="noisy_stt",
        twin_of_id="ds_ml_001_a01",
        relevance_label="relevant",
        concept_labels={"c1": "covered", "c2": "covered", "c3": "missing"},
        quality_score=69.0,
        rubric_breakdown=RubricBreakdown(relevance=14, concepts=35, depth=8, structure=12),
        annotator_id="author",
    )
    assert ans.twin_of_id == "ds_ml_001_a01"


def test_evaluation_signal_json_roundtrip() -> None:
    signal = EvaluationSignal(
        model_version="ml_eval-v0.1",
        relevance=RelevanceResult(
            label="relevant",
            probs={"relevant": 0.9, "partial": 0.08, "irrelevant": 0.02},
        ),
        semantic_similarity=SemanticSimilarityResult(reference_sim=0.78, max_concept_sim=0.84),
        concept_coverage=[
            ConceptCoverageItem(
                concept_id="c1",
                status="covered",
                entailment_prob=0.92,
                contradiction_prob=0.01,
                evidence_span="memorizes training noise",
            )
        ],
        coverage_ratio=0.67,
        structure_indicators=StructureIndicators(
            addresses_question=True,
            has_example=False,
            word_count=24,
            repetition_ratio=0.05,
            filler_rate=0.0,
        ),
        quality_score=QualityScoreResult(
            score=71.0,
            uncertainty_band=7.5,
            breakdown=RubricBreakdown(relevance=14, concepts=36, depth=9, structure=12),
        ),
        next_move_hint=NextMoveHint(action="clarify", target_concept_id="c3"),
    )
    restored = EvaluationSignal.model_validate_json(signal.model_dump_json())
    assert restored == signal
