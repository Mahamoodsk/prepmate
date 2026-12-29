"""Tests covering SDE, AI Engineer, and ML Engineer banks, seeding, and ML evaluation."""

from __future__ import annotations

import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT_DIR = ROOT / "artifacts" / "v1"
sys.path.insert(0, str(ROOT / "scripts"))

from validate_data import load_questions  # noqa: E402

from backend.config import get_settings  # noqa: E402
from backend.main import create_app  # noqa: E402
from interview_engine.engine import AIInterviewEngine, InterviewState  # noqa: E402
from ml_eval.evaluator import PrepMateEvaluator  # noqa: E402
from ml_eval.preprocess import preprocess_text  # noqa: E402
from ml_eval.schemas import EvaluationSignal  # noqa: E402


def test_all_four_role_question_banks_balanced_and_unique() -> None:
    files = {
        "data_scientist": ROOT / "data" / "processed" / "questions_ds_v2.jsonl",
        "sde": ROOT / "data" / "processed" / "questions_sde_v1.jsonl",
        "ai_engineer": ROOT / "data" / "processed" / "questions_ai_v1.jsonl",
        "ml_engineer": ROOT / "data" / "processed" / "questions_mle_v1.jsonl",
    }
    expected_counts = {"data_scientist": 56, "sde": 27, "ai_engineer": 33, "ml_engineer": 30}
    expected_topics = {
        "sde": {
            "programming_languages",
            "data_structures_algorithms",
            "oop",
            "dbms",
            "operating_systems",
            "computer_networks",
            "problem_solving",
            "sql",
            "system_design",
        },
        "ai_engineer": {
            "ai_fundamentals",
            "machine_learning",
            "deep_learning",
            "neural_networks",
            "nlp",
            "llms",
            "rag",
            "vector_databases",
            "prompt_engineering",
            "ai_app_development",
            "model_deployment",
        },
        "ml_engineer": {
            "python",
            "ml_algorithms",
            "feature_engineering",
            "model_training",
            "model_evaluation",
            "deep_learning",
            "mlops",
            "model_deployment",
            "data_pipelines",
            "ml_system_design",
        },
    }

    seen_ids: set[str] = set()
    seen_texts: set[str] = set()
    for role, path in files.items():
        loaded, errors = load_questions(path)
        assert errors == []
        assert len(loaded) == expected_counts[role]
        assert all(q.role == role for q in loaded.values())
        for q in loaded.values():
            assert q.question_id not in seen_ids
            seen_ids.add(q.question_id)
            norm = q.question_text.strip().lower()
            assert norm not in seen_texts
            seen_texts.add(norm)

        if role in expected_topics:
            topics = {q.topic for q in loaded.values()}
            assert topics == expected_topics[role]
            for topic in topics:
                diffs = Counter(q.difficulty for q in loaded.values() if q.topic == topic)
                assert diffs == {"easy": 1, "medium": 1, "hard": 1}


def test_default_settings_seed_all_four_roles_and_start_sessions(tmp_path: Path) -> None:
    cfg = replace(get_settings(), database_url=f"sqlite:///{tmp_path / 'multi_role.db'}")
    app = create_app(cfg)
    with TestClient(app) as client:
        roles = client.get("/roles")
        assert roles.status_code == 200
        counts = {r["role_name"]: r["question_count"] for r in roles.json()}
        assert counts == {
            "data_scientist": 56,
            "sde": 27,
            "ai_engineer": 33,
            "ml_engineer": 30,
        }

        reg = client.post(
            "/auth/register",
            json={"name": "Kiran", "email": "kiran@example.com", "password": "strongpassword123"},
        )
        assert reg.status_code == 201
        headers = {"Authorization": f"Bearer {reg.json()['access_token']}"}

        for role_name, expected_label in (
            ("sde", "Software Development Engineer (SDE)"),
            ("ai_engineer", "AI Engineer"),
            ("ml_engineer", "Machine Learning Engineer"),
        ):
            created = client.post(
                "/sessions",
                headers=headers,
                json={
                    "role": role_name,
                    "difficulty": "medium",
                    "duration_minutes": 15,
                    "mode": "live_mock",
                    "consent_acknowledged": True,
                },
            )
            assert created.status_code == 201
            payload = created.json()
            assert expected_label in payload["greeting"]
            assert payload["session"]["questions_planned"] == 4


def test_multi_role_preprocess_and_engine_deepen_phrasing() -> None:
    prep = preprocess_text("Use a B-tree index, async I/O, CI/CD, and t c p or l l m.")
    toks = set(prep.lexical_tokens)
    for expected in ("btree", "io", "cicd", "tcp", "llm"):
        assert expected in toks

    sde_qs, _ = load_questions(ROOT / "data" / "processed" / "questions_sde_v1.jsonl")
    q1 = sde_qs["sde_os_001"]
    q2 = sde_qs["sde_dbms_001"]
    engine = AIInterviewEngine()
    state = InterviewState(role="sde", difficulty="easy")
    sig = EvaluationSignal(
        model_version="test",
        relevance={
            "label": "relevant",
            "probs": {"relevant": 0.9, "partial": 0.08, "irrelevant": 0.02},
        },
        semantic_similarity={"reference_sim": 0.8, "max_concept_sim": 0.82},
        concept_coverage=[
            {
                "concept_id": "c1",
                "status": "covered",
                "entailment_prob": 0.9,
                "contradiction_prob": 0.02,
            }
        ],
        coverage_ratio=0.9,
        structure_indicators={
            "addresses_question": True,
            "has_example": True,
            "word_count": 30,
            "repetition_ratio": 0.0,
            "filler_rate": 0.0,
        },
        quality_score={
            "score": 88.0,
            "uncertainty_band": 8.0,
            "breakdown": {"relevance": 14, "concepts": 45, "depth": 15, "structure": 14},
        },
        next_move_hint={"action": "deepen", "target_concept_id": None},
    )
    turn = engine.decide_next_turn(state, q1, "strong answer", sig, q2)
    assert turn.intent == "follow_up_deepen"
    assert "production system" in turn.utterance
    assert "dataset" not in turn.utterance


@pytest.mark.skipif(
    not (ARTIFACT_DIR / "metadata.json").exists(),
    reason="Stage 1 artifacts not built yet.",
)
def test_evaluator_zero_shot_sanity_on_sde_ai_and_mle() -> None:
    ev = PrepMateEvaluator(ARTIFACT_DIR)
    sde_qs, _ = load_questions(ROOT / "data" / "processed" / "questions_sde_v1.jsonl")
    ai_qs, _ = load_questions(ROOT / "data" / "processed" / "questions_ai_v1.jsonl")
    mle_qs, _ = load_questions(ROOT / "data" / "processed" / "questions_mle_v1.jsonl")

    cases = [
        (
            sde_qs["sde_os_001"],
            "Processes run in isolated virtual address spaces with independent resources, whereas "
            "threads share the process heap and file descriptors while keeping private stacks. "
            "Context switching between threads is significantly lighter than switching processes.",
            "Threads have completely isolated virtual memory spaces while processes share the same "
            "heap memory, and switching processes is faster than switching threads.",
        ),
        (
            ai_qs["ai_rag_001"],
            "RAG retrieves up-to-date or private external documents at query time instead of "
            "relying only on frozen training weights, which reduces hallucinations, enables source "
            "citations, and avoids full model retraining when documents update.",
            "RAG freezes all private documents permanently inside LLM weights at pre-training so "
            "external retrieval is unnecessary and requires retraining whenever docs change.",
        ),
        (
            mle_qs["mle_ops_002"],
            "Data drift means input feature distributions P(X) change from training data, which we "
            "monitor immediately with statistical tests without labels. Concept drift means P(Y|X) "
            "shifts so the mapping to ground truth changes, tracked via delayed labels or audits.",
            "Data drift means the target label relationship P(Y|X) changes while P(X) stays fixed, "
            "and concept drift means input column distributions shift without affecting labels.",
        ),
    ]

    for q, good_ans, wrong_ans in cases:
        good = ev.evaluate(q, good_ans)
        wrong = ev.evaluate(q, wrong_ans)
        idk = ev.evaluate(q, "Sorry, I don't know.")
        assert good.quality_score.score > wrong.quality_score.score, q.question_id
        assert good.quality_score.score > idk.quality_score.score, q.question_id
        assert good.quality_score.score >= 70.0, (q.question_id, good.quality_score.score)
        assert idk.relevance.label == "irrelevant"
