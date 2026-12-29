"""Data and engine-contract schemas for PrepMate's ML Evaluation Engine.

These Pydantic models enforce two critical guarantees before any ML model is trained:
1. Dataset integrity: every question has weighted atomic concepts, and every labeled
   answer adheres strictly to the 0-100 rubric breakdown.
2. Engine decoupling: the ML Evaluation Engine outputs a strict `EvaluationSignal`
   JSON contract consumed read-only by the AI Interview Engine (Stage 2).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

Role = Literal["data_scientist", "sde", "ai_engineer", "ml_engineer"]
Difficulty = Literal["easy", "medium", "hard"]
RelevanceLabel = Literal["relevant", "partial", "irrelevant"]
ConceptStatus = Literal["covered", "partial", "missing", "contradicted"]
SourceType = Literal["human", "synthetic", "noisy_stt"]
AnswerArchetype = Literal[
    "complete",
    "concise_paraphrase",
    "partial",
    "vague",
    "adversarial_contradiction",
    "topic_drift",
    "irrelevant",
    "noisy_stt_twin",
]
NextMoveAction = Literal["deepen", "clarify", "scaffold", "advance"]


class ExpectedConcept(BaseModel):
    """A single atomic technical concept expected in a strong answer."""

    id: str = Field(..., min_length=1, pattern=r"^c\d+$", examples=["c1"])
    text: str = Field(..., min_length=5)
    weight: float = Field(default=1.0, gt=0.0, le=5.0)
    is_critical: bool = Field(default=True)


class Question(BaseModel):
    """A structured interview question with reference answer and atomic concepts."""

    question_id: str = Field(..., min_length=3, examples=["ds_ml_001"])
    role: Role
    topic: str = Field(..., min_length=2)
    difficulty: Difficulty
    question_text: str = Field(..., min_length=10)
    reference_answer: str = Field(..., min_length=15)
    expected_concepts: list[ExpectedConcept] = Field(..., min_length=1)
    source: str = Field(default="original", min_length=2)
    source_url: str | None = Field(default=None)

    @model_validator(mode="after")
    def validate_unique_concept_ids(self) -> Question:
        ids = [c.id for c in self.expected_concepts]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Duplicate concept IDs found in question {self.question_id}: {ids}")
        return self


class RubricBreakdown(BaseModel):
    """Deterministic 0-100 scoring rubric anchors."""

    relevance: float = Field(..., ge=0.0, le=15.0)
    concepts: float = Field(..., ge=0.0, le=50.0)
    depth: float = Field(..., ge=0.0, le=20.0)
    structure: float = Field(..., ge=0.0, le=15.0)

    @property
    def total(self) -> float:
        return round(self.relevance + self.concepts + self.depth + self.structure, 2)


class LabeledAnswer(BaseModel):
    """A single human-verified labeled (question, candidate_answer) row."""

    answer_id: str = Field(..., min_length=3, examples=["ds_ml_001_a01"])
    question_id: str = Field(..., min_length=3, examples=["ds_ml_001"])
    candidate_answer: str = Field(..., min_length=1)
    archetype: AnswerArchetype
    source_type: SourceType
    twin_of_id: str | None = Field(
        default=None,
        description="Required when source_type == 'noisy_stt'; points to the clean twin answer_id.",
    )
    relevance_label: RelevanceLabel
    concept_labels: dict[str, ConceptStatus] = Field(default_factory=dict)
    quality_score: float = Field(..., ge=0.0, le=100.0)
    rubric_breakdown: RubricBreakdown | None = None
    annotator_id: str = Field(..., min_length=1, examples=["author", "peer_01"])
    rubric_version: str = Field(default="v1.0")

    @model_validator(mode="after")
    def validate_consistency(self) -> LabeledAnswer:
        if self.source_type == "noisy_stt" and not self.twin_of_id:
            raise ValueError("twin_of_id is required when source_type is 'noisy_stt'.")
        if self.rubric_breakdown is not None:
            diff = abs(self.quality_score - self.rubric_breakdown.total)
            if diff > 0.5:
                raise ValueError(
                    f"quality_score ({self.quality_score}) does not match "
                    f"rubric_breakdown total ({self.rubric_breakdown.total})."
                )
        return self


class RelevanceResult(BaseModel):
    label: RelevanceLabel
    probs: dict[RelevanceLabel, float]


class SemanticSimilarityResult(BaseModel):
    reference_sim: float = Field(..., ge=-1.0, le=1.0)
    max_concept_sim: float = Field(..., ge=-1.0, le=1.0)


class ConceptCoverageItem(BaseModel):
    concept_id: str
    status: ConceptStatus
    entailment_prob: float = Field(..., ge=0.0, le=1.0)
    contradiction_prob: float = Field(..., ge=0.0, le=1.0)
    evidence_span: str = ""


class MisconceptionFlag(BaseModel):
    concept_id: str
    reason: str


class StructureIndicators(BaseModel):
    """Objective text-structure indicators (never psychological/confidence claims)."""

    addresses_question: bool
    has_example: bool
    word_count: int = Field(..., ge=0)
    repetition_ratio: float = Field(..., ge=0.0, le=1.0)
    filler_rate: float = Field(..., ge=0.0, le=1.0)


class QualityScoreResult(BaseModel):
    score: float = Field(..., ge=0.0, le=100.0)
    uncertainty_band: float = Field(..., ge=0.0)
    breakdown: RubricBreakdown


class NextMoveHint(BaseModel):
    action: NextMoveAction
    target_concept_id: str | None = None


class EvaluationSignal(BaseModel):
    """Read-only JSON contract emitted by the ML Evaluation Engine for each answer."""

    model_version: str
    relevance: RelevanceResult
    semantic_similarity: SemanticSimilarityResult
    concept_coverage: list[ConceptCoverageItem]
    coverage_ratio: float = Field(..., ge=0.0, le=1.0)
    misconception_flags: list[MisconceptionFlag] = Field(default_factory=list)
    structure_indicators: StructureIndicators
    quality_score: QualityScoreResult
    next_move_hint: NextMoveHint
