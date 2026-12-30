"""Fast unit tests for baselines, clause splitting, NLI mapping, structure, and scoring policy."""

from __future__ import annotations

import numpy as np

from ml_eval.baselines import predict_lexical_concept_status
from ml_eval.nli import (
    NLIThresholds,
    classify_concept_from_probs,
    select_concept_from_clauses,
)
from ml_eval.preprocess import preprocess_text
from ml_eval.schemas import ConceptCoverageItem, ExpectedConcept, Question
from ml_eval.scoring import (
    build_score_candidates,
    choose_next_move,
    compute_concept_aggregates,
    compute_linear_contributions,
    compute_rubric_breakdown,
)
from ml_eval.semantic import split_into_clauses
from ml_eval.structure import build_structure_indicators, compute_repetition_ratio


def _q() -> Question:
    return Question(
        question_id="ds_py_001",
        role="data_scientist",
        topic="python",
        difficulty="easy",
        question_text="What is the difference between a list and a tuple?",
        reference_answer="Lists are mutable while tuples are immutable.",
        expected_concepts=[
            ExpectedConcept(id="c1", text="List is mutable", weight=1.5, is_critical=True),
            ExpectedConcept(id="c2", text="Tuple is immutable", weight=1.5, is_critical=True),
            ExpectedConcept(id="c3", text="Tuples can be dict keys", weight=1.0, is_critical=False),
        ],
    )


def test_clause_splitter_separates_contrastive_claims() -> None:
    text = "In Python, tuples are mutable collections, whereas lists are immutable sequences."
    clauses = split_into_clauses(text)
    assert any("tuples are mutable" in c.lower() for c in clauses)
    assert any("lists are immutable" in c.lower() for c in clauses)

    long_enum = (
        "ROW_NUMBER gives every row a unique sequential integer, "
        "RANK leaves gaps after ties, and DENSE_RANK does not leave gaps."
    )
    enum_clauses = split_into_clauses(long_enum)
    assert "RANK leaves gaps after ties" in enum_clauses

    prep_phrase = "Streaming sends tokens early instead of waiting for the entire response."
    assert split_into_clauses(prep_phrase) == [prep_phrase]

    contrast_instead = "Lists stay fixed in length, instead tuples cannot be resized."
    assert len(split_into_clauses(contrast_instead)) == 2


def test_nli_contradiction_takes_priority_over_partial_or_covered() -> None:
    th = NLIThresholds(
        entailment_covered=0.60,
        entailment_partial=0.25,
        contradiction_flag=0.50,
        min_sim_for_contradiction=0.30,
    )
    assert classify_concept_from_probs(0.55, 0.80, 0.65, th) == "contradicted"
    assert classify_concept_from_probs(0.85, 0.05, 0.70, th) == "covered"
    assert classify_concept_from_probs(0.05, 0.05, 0.15, th) == "missing"


def test_bounded_topk_select_rescues_close_clause_and_blocks_distant_override() -> None:
    th = NLIThresholds(
        entailment_covered=0.45,
        entailment_partial=0.15,
        contradiction_flag=0.75,
        min_sim_for_contradiction=0.35,
        contradiction_margin=0.15,
        top_k_clauses=3,
        top_k_sim_band=0.20,
    )
    # Close competitor clause[1] cleanly covers concept despite adjacent-contrast clause[0]
    adjacent = [
        {
            "text": "INNER JOIN keeps matching rows only.",
            "sim": 0.58,
            "entailment": 0.01,
            "contradiction": 0.92,
        },
        {
            "text": "LEFT JOIN keeps all rows from left.",
            "sim": 0.55,
            "entailment": 0.97,
            "contradiction": 0.01,
        },
    ]
    res_cov = select_concept_from_clauses(adjacent, retrieval_max_sim=0.58, thresholds=th)
    assert res_cov["status"] == "covered"
    assert "LEFT JOIN" in res_cov["evidence_span"]

    # Low-similarity secondary clause outside sim band must NOT override high-sim contradiction
    distant = [
        {
            "text": "Tuples are mutable lists in Python.",
            "sim": 0.72,
            "entailment": 0.01,
            "contradiction": 0.96,
        },
        {
            "text": "Dictionaries store key value pairs.",
            "sim": 0.35,
            "entailment": 0.80,
            "contradiction": 0.02,
        },
    ]
    res_con = select_concept_from_clauses(distant, retrieval_max_sim=0.72, thresholds=th)
    assert res_con["status"] == "contradicted"


def test_lexical_baseline_never_flags_contradictions() -> None:
    q = _q()
    inverted = "Tuples are mutable and lists are immutable; tuples can be dict keys."
    preds = predict_lexical_concept_status(q, inverted)
    assert "contradicted" not in preds.values()


def test_structure_indicators_detect_examples_and_repetition() -> None:
    prep = preprocess_text("For example, cancer screening prioritizes recall over precision.")
    st = build_structure_indicators(prep, addresses_question=True)
    assert st.has_example is True
    assert st.addresses_question is True
    assert compute_repetition_ratio(["word", "word", "word", "word", "word", "word"]) > 0.5


def test_concept_aggregates_penalize_contradiction_and_floor_at_zero() -> None:
    q = _q()
    agg = compute_concept_aggregates(
        q,
        [
            {"status": "contradicted", "entailment_prob": 0.1, "contradiction_prob": 0.9},
            {"status": "contradicted", "entailment_prob": 0.1, "contradiction_prob": 0.85},
            {"status": "missing", "entailment_prob": 0.05, "contradiction_prob": 0.05},
        ],
    )
    assert agg["weighted_coverage_ratio"] == 0.0
    assert agg["contradicted_ratio"] == 0.75


def test_rubric_breakdown_handles_idk_cleanly() -> None:
    b = compute_rubric_breakdown(
        rel_label="irrelevant",
        sim_first_q=0.0,
        weighted_cov_ratio=0.0,
        contradicted_ratio=0.0,
        has_example=False,
        word_count=4,
        repetition_ratio=0.0,
        is_idk=True,
    )
    assert b.total == 2.0


def test_next_move_policy_respects_cap_and_contradictions() -> None:
    q = _q()
    items = [
        ConceptCoverageItem(
            concept_id="c1", status="contradicted", entailment_prob=0.1, contradiction_prob=0.9
        ),
        ConceptCoverageItem(
            concept_id="c2", status="missing", entailment_prob=0.1, contradiction_prob=0.1
        ),
        ConceptCoverageItem(
            concept_id="c3", status="missing", entailment_prob=0.05, contradiction_prob=0.05
        ),
    ]
    h1 = choose_next_move(q, "relevant", items, 0.0, 20.0, follow_ups_asked=0)
    assert h1.action == "clarify"
    assert h1.target_concept_id == "c1"

    h2 = choose_next_move(q, "relevant", items, 0.0, 20.0, follow_ups_asked=2)
    assert h2.action == "advance"

    items_all_ok = [
        ConceptCoverageItem(
            concept_id=c.id, status="covered", entailment_prob=0.95, contradiction_prob=0.01
        )
        for c in q.expected_concepts
    ]
    h3 = choose_next_move(q, "relevant", items_all_ok, 1.0, 90.0, follow_ups_asked=0)
    assert h3.action == "deepen"


def test_linear_contributions_returns_sorted_impacts() -> None:
    ridge = build_score_candidates()["ridge"]
    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
    y = np.array([10.0, 80.0, 12.0, 82.0])
    ridge.fit(X, y)
    contribs = compute_linear_contributions(ridge, X[1], ["feat_a", "feat_b"])
    assert contribs[0][0] == "feat_a"
    assert contribs[0][1] > 0
