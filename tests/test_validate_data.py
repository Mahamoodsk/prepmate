"""Tests for the dataset validator and the real Data Scientist v1 question bank."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from validate_data import load_answers, load_questions  # noqa: E402


def test_real_ds_question_bank_is_valid() -> None:
    path = ROOT / "data" / "processed" / "questions_ds_v1.jsonl"
    questions, errors = load_questions(path)
    assert errors == []
    assert len(questions) == 32
    topics = {q.topic for q in questions.values()}
    assert len(topics) == 8
    for topic in topics:
        assert sum(1 for q in questions.values() if q.topic == topic) == 4


def test_real_ds_question_bank_v2_is_valid() -> None:
    path = ROOT / "data" / "processed" / "questions_ds_v2.jsonl"
    questions, errors = load_questions(path)
    assert errors == []
    assert len(questions) == 56
    texts = [q.question_text.strip().lower() for q in questions.values()]
    assert len(texts) == len(set(texts))
    topics = {q.topic for q in questions.values()}
    assert len(topics) == 11
    adapted = [q for q in questions.values() if q.source != "original"]
    assert len(adapted) == 24
    assert all(q.source_url for q in adapted)


def test_load_answers_catches_referential_errors(tmp_path: Path) -> None:
    q_path = ROOT / "data" / "processed" / "questions_ds_v1.jsonl"
    questions, _ = load_questions(q_path)

    bad_answers = [
        {
            "answer_id": "ans_001",
            "question_id": "does_not_exist",
            "candidate_answer": "sample",
            "archetype": "partial",
            "source_type": "human",
            "relevance_label": "partial",
            "concept_labels": {},
            "quality_score": 40.0,
            "annotator_id": "author",
        },
        {
            "answer_id": "ans_002",
            "question_id": "ds_ml_001",
            "candidate_answer": "sample",
            "archetype": "partial",
            "source_type": "human",
            "relevance_label": "relevant",
            "concept_labels": {"c99": "covered"},
            "quality_score": 40.0,
            "annotator_id": "author",
        },
        {
            "answer_id": "ans_003",
            "question_id": "ds_ml_001",
            "candidate_answer": "um sample",
            "archetype": "noisy_stt_twin",
            "source_type": "noisy_stt",
            "twin_of_id": "missing_twin",
            "relevance_label": "relevant",
            "concept_labels": {"c1": "covered"},
            "quality_score": 40.0,
            "annotator_id": "author",
        },
    ]
    a_path = tmp_path / "bad_answers.jsonl"
    a_path.write_text("\n".join(json.dumps(row) for row in bad_answers), encoding="utf-8")

    _, errors = load_answers(a_path, questions)
    assert any("Unknown question_id" in e for e in errors)
    assert any("Unknown concept_ids" in e for e in errors)
    assert any("missing twin_of_id" in e for e in errors)
