"""Tests for Stage 3: weak-topic planning, adaptive difficulty, voice metrics & transient STT."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.main import create_app
from backend.models import QuestionRecord, Role, TopicPerformance
from backend.services import select_question_plan
from ml_eval.schemas import (
    ConceptCoverageItem,
    EvaluationSignal,
    NextMoveHint,
    QualityScoreResult,
    Question,
    RelevanceResult,
    RubricBreakdown,
    SemanticSimilarityResult,
    StructureIndicators,
)

ROOT = Path(__file__).resolve().parents[1]


class _FixedEvaluator:
    def __init__(self, score: float, action: str = "advance") -> None:
        self.score = score
        self.action = action

    def evaluate(
        self,
        question: Question,
        candidate_answer: str,
        follow_ups_asked: int = 0,
    ) -> EvaluationSignal:
        return EvaluationSignal(
            model_version="stage3-stub",
            relevance=RelevanceResult(
                label="relevant",
                probs={"relevant": 0.9, "partial": 0.08, "irrelevant": 0.02},
            ),
            semantic_similarity=SemanticSimilarityResult(reference_sim=0.8, max_concept_sim=0.8),
            concept_coverage=[
                ConceptCoverageItem(
                    concept_id=question.expected_concepts[0].id,
                    status="covered",
                    entailment_prob=0.9,
                    contradiction_prob=0.02,
                )
            ],
            coverage_ratio=0.9,
            structure_indicators=StructureIndicators(
                addresses_question=True,
                has_example=True,
                word_count=len(candidate_answer.split()),
                repetition_ratio=0.0,
                filler_rate=0.0,
            ),
            quality_score=QualityScoreResult(
                score=self.score,
                uncertainty_band=8.0,
                breakdown=RubricBreakdown(relevance=14, concepts=45, depth=15, structure=14),
            ),
            next_move_hint=NextMoveHint(action=self.action, target_concept_id=None),  # type: ignore[arg-type]
        )


class _StubSTT:
    name = "stub-whisper-ram"

    def transcribe_bytes(self, audio_bytes: bytes, language: str = "en") -> str:
        assert len(audio_bytes) > 0
        return "Lists are mutable while tuples are immutable."


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        database_url=f"sqlite:///{tmp_path / 'stage3_test.db'}",
        jwt_secret_key="test-secret-only-not-for-prod-1234567890",
        jwt_algorithm="HS256",
        access_token_expire_minutes=30,
        cors_origins=["http://localhost:5173"],
        llm_api_base_url="",
        llm_api_key="",
        llm_model="",
        questions_seed_path=ROOT / "data" / "processed" / "questions_ds_v2.jsonl",
    )


def _register(client: TestClient, email: str) -> tuple[dict[str, str], str]:
    r = client.post(
        "/auth/register",
        json={"name": "Learner", "email": email, "password": "strongpassword123"},
    )
    assert r.status_code == 201
    return {"Authorization": f"Bearer {r.json()['access_token']}"}, r.json()["user"]["user_id"]


def test_weak_topics_prioritized_in_plan(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path), evaluator=_FixedEvaluator(88.0))
    with TestClient(app) as client:
        headers, user_id = _register(client, "weak@example.com")
        with app.state.session_factory() as db:
            role = db.query(Role).filter_by(role_name="data_scientist").one()
            plan = select_question_plan(
                db,
                role.role_id,
                "medium",
                15,
                seed=7,
                weak_topics=["sql", "probability"],
            )
            assert plan[0].topic == "sql"
            assert plan[1].topic == "probability"

            db.add(
                TopicPerformance(
                    user_id=user_id,
                    topic="statistics",
                    average_score=42.0,
                    questions_attempted=2,
                )
            )
            db.commit()

        created = client.post(
            "/sessions",
            headers=headers,
            json={"role": "data_scientist", "duration_minutes": 15, "consent_acknowledged": True},
        )
        assert created.status_code == 201
        first_qid = created.json()["session"]["current_question_id"]
        with app.state.session_factory() as db:
            first_q = db.get(QuestionRecord, first_qid)
            assert first_q is not None
            assert first_q.topic == "statistics"


def test_adaptive_difficulty_and_voice_delivery_metrics(tmp_path: Path) -> None:
    # High score (>=82) steps easy -> medium in practice mode and hides adaptive_note in live_mock
    app = create_app(_settings(tmp_path), evaluator=_FixedEvaluator(score=90.0, action="advance"))
    with TestClient(app) as client:
        headers, _ = _register(client, "adapt@example.com")
        sid = client.post(
            "/sessions",
            headers=headers,
            json={
                "role": "data_scientist",
                "difficulty": "easy",
                "duration_minutes": 15,
                "mode": "practice",
                "consent_acknowledged": True,
                "consent_save_transcript": True,
            },
        ).json()["session"]["session_id"]

        res = client.post(
            f"/sessions/{sid}/answers",
            headers=headers,
            json={
                "answer_text": "One two three four five six seven eight nine ten eleven twelve",
                "voice_metrics": {
                    "input_mode": "voice_browser_stt",
                    "duration_seconds": 6.0,
                    "pause_count": 2,
                    "longest_pause_seconds": 2.8,
                },
            },
        )
        assert res.status_code == 200
        body = res.json()
        assert body["active_difficulty"] == "medium"
        assert body["adaptive_note"] is not None

        rep = client.post(f"/sessions/{sid}/end", headers=headers).json()
        comm = rep["communication_indicators"]
        assert comm["voice_turn_count"] == 1
        assert comm["avg_speaking_pace_wpm"] == 120.0
        assert comm["total_pauses"] == 2

        # Live mock must hide adaptive_note mid-interview
        msid = client.post(
            "/sessions",
            headers=headers,
            json={
                "role": "data_scientist",
                "difficulty": "easy",
                "duration_minutes": 15,
                "mode": "live_mock",
                "consent_acknowledged": True,
            },
        ).json()["session"]["session_id"]
        mres = client.post(
            f"/sessions/{msid}/answers",
            headers=headers,
            json={"answer_text": "Strong live answer."},
        ).json()
        assert mres["adaptive_note"] is None


def test_transient_voice_transcribe_endpoint(tmp_path: Path) -> None:
    app = create_app(
        _settings(tmp_path),
        evaluator=_FixedEvaluator(80.0),
        stt_provider=_StubSTT(),
    )
    with TestClient(app) as client:
        headers, _ = _register(client, "stt@example.com")
        status_r = client.get("/voice/status")
        assert status_r.status_code == 200
        assert status_r.json()["raw_audio_retained"] is False
        assert status_r.json()["transient_whisper_available"] is True

        ok = client.post(
            "/voice/transcribe",
            headers=headers,
            files={"audio": ("sample.webm", b"fake-audio-bytes", "audio/webm")},
        )
        assert ok.status_code == 200
        assert ok.json()["retained"] is False
        assert "immutable" in ok.json()["transcript"]

        bad_type = client.post(
            "/voice/transcribe",
            headers=headers,
            files={"audio": ("bad.txt", b"not-audio", "text/plain")},
        )
        assert bad_type.status_code == 415

        empty = client.post(
            "/voice/transcribe",
            headers=headers,
            files={"audio": ("empty.webm", b"", "audio/webm")},
        )
        assert empty.status_code == 400
