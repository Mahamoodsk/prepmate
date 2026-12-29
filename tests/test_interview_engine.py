"""Unit tests for the decoupled AI Interview Engine and live_mock guardrails."""

from __future__ import annotations

from interview_engine.engine import AIInterviewEngine, InterviewState
from ml_eval.schemas import (
    ConceptCoverageItem,
    EvaluationSignal,
    ExpectedConcept,
    NextMoveHint,
    QualityScoreResult,
    Question,
    RelevanceResult,
    RubricBreakdown,
    SemanticSimilarityResult,
    StructureIndicators,
)


def _questions() -> tuple[Question, Question]:
    q1 = Question(
        question_id="ds_py_001",
        role="data_scientist",
        topic="python",
        difficulty="easy",
        question_text="What is the difference between a list and a tuple in Python?",
        reference_answer=(
            "Lists are mutable sequences allowing in-place updates while tuples are "
            "immutable sequences suitable for fixed records and hashable dictionary keys."
        ),
        expected_concepts=[
            ExpectedConcept(id="c1", text="List is mutable", weight=1.5, is_critical=True),
            ExpectedConcept(id="c2", text="Tuple is immutable", weight=1.5, is_critical=True),
        ],
    )
    q2 = Question(
        question_id="ds_sql_001",
        role="data_scientist",
        topic="sql",
        difficulty="easy",
        question_text="What is the difference between WHERE and HAVING in SQL?",
        reference_answer=(
            "WHERE filters rows before GROUP BY while HAVING filters groups after aggregation."
        ),
        expected_concepts=[
            ExpectedConcept(id="c1", text="WHERE filters before GROUP BY", weight=1.5),
            ExpectedConcept(id="c2", text="HAVING filters after GROUP BY", weight=1.5),
        ],
    )
    return q1, q2


def _signal(action: str, target: str | None = None, score: float = 65.0) -> EvaluationSignal:
    return EvaluationSignal(
        model_version="ml_eval-v1.1-starter",
        relevance=RelevanceResult(
            label="irrelevant" if action == "scaffold" else "relevant",
            probs={"relevant": 0.9, "partial": 0.08, "irrelevant": 0.02},
        ),
        semantic_similarity=SemanticSimilarityResult(reference_sim=0.7, max_concept_sim=0.75),
        concept_coverage=[
            ConceptCoverageItem(
                concept_id="c1", status="covered", entailment_prob=0.8, contradiction_prob=0.05
            )
        ],
        coverage_ratio=0.9 if action == "deepen" else 0.5,
        structure_indicators=StructureIndicators(
            addresses_question=True,
            has_example=False,
            word_count=20,
            repetition_ratio=0.0,
            filler_rate=0.0,
        ),
        quality_score=QualityScoreResult(
            score=score,
            uncertainty_band=9.0,
            breakdown=RubricBreakdown(relevance=13, concepts=32, depth=8, structure=12),
        ),
        next_move_hint=NextMoveHint(action=action, target_concept_id=target),  # type: ignore[arg-type]
    )


class _SpoilerLLM:
    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, str]:
        return {"utterance": "You scored 42/100 because you missed that lists are mutable."}


class _FailingLLM:
    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, str]:
        raise TimeoutError("Simulated LLM API timeout")


def test_greeting_and_follow_up_cap() -> None:
    q1, q2 = _questions()
    engine = AIInterviewEngine()
    state = InterviewState(role="data_scientist", difficulty="medium", mode="live_mock")

    greet = engine.build_greeting(state)
    assert greet.intent == "greeting"
    assert "Data Scientist" in greet.utterance

    opening = engine.build_opening_question(state, q1)
    assert opening.intent == "ask_main"
    assert opening.target_question_id == q1.question_id

    t1 = engine.decide_next_turn(state, q1, "partial answer", _signal("clarify", "c2"), q2)
    t2 = engine.decide_next_turn(state, q1, "still partial", _signal("clarify", "c2"), q2)
    t3 = engine.decide_next_turn(state, q1, "still partial", _signal("clarify", "c2"), q2)
    assert t1.intent == "follow_up_clarify"
    assert t2.intent == "follow_up_clarify"
    # Hard cap: 3rd attempt must advance to q2
    assert t3.intent == "ask_main"
    assert t3.target_question_id == q2.question_id


def test_live_mock_blocks_score_leakage_and_falls_back() -> None:
    q1, q2 = _questions()
    engine = AIInterviewEngine(llm_provider=_SpoilerLLM())
    state = InterviewState(role="data_scientist", difficulty="easy", mode="live_mock")

    turn = engine.decide_next_turn(state, q1, "my answer", _signal("clarify", "c2"), q2)
    assert turn.used_fallback is True
    assert "42/100" not in turn.utterance


def test_llm_timeout_falls_back_gracefully() -> None:
    q1, q2 = _questions()
    engine = AIInterviewEngine(llm_provider=_FailingLLM())
    state = InterviewState(role="data_scientist", difficulty="easy", mode="live_mock")

    turn = engine.decide_next_turn(state, q1, "strong answer", _signal("deepen", score=90.0), q2)
    assert turn.intent == "follow_up_deepen"
    assert turn.used_fallback is True
    assert "trade-offs" in turn.utterance


def test_wrap_up_when_no_next_question() -> None:
    q1, _ = _questions()
    engine = AIInterviewEngine()
    state = InterviewState(role="data_scientist", difficulty="easy", max_follow_ups=0)

    turn = engine.decide_next_turn(state, q1, "done", _signal("advance"), None)
    assert turn.intent == "wrap_up"
