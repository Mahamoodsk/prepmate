"""Tests for Phase 2.2 session lifecycle, focus policy, WebSocket, and live ML hookup."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.config import Settings
from backend.main import create_app
from backend.models import InterviewResponse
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
ARTIFACT_DIR = ROOT / "artifacts" / "v1"


class _StubEvaluator:
    """Fast deterministic evaluator stub for API/policy tests."""

    def __init__(self, score: float = 62.0, action: str = "clarify") -> None:
        self.score = score
        self.action = action

    def evaluate(
        self,
        question: Question,
        candidate_answer: str,
        follow_ups_asked: int = 0,
    ) -> EvaluationSignal:
        target = question.expected_concepts[0].id if question.expected_concepts else None
        action = "advance" if follow_ups_asked >= 2 else self.action
        return EvaluationSignal(
            model_version="stub-test-v1",
            relevance=RelevanceResult(
                label="relevant",
                probs={"relevant": 0.9, "partial": 0.08, "irrelevant": 0.02},
            ),
            semantic_similarity=SemanticSimilarityResult(reference_sim=0.72, max_concept_sim=0.78),
            concept_coverage=[
                ConceptCoverageItem(
                    concept_id=question.expected_concepts[0].id,
                    status="partial",
                    entailment_prob=0.45,
                    contradiction_prob=0.05,
                    evidence_span="sample span",
                )
            ],
            coverage_ratio=0.5,
            structure_indicators=StructureIndicators(
                addresses_question=True,
                has_example=False,
                word_count=len(candidate_answer.split()),
                repetition_ratio=0.0,
                filler_rate=0.0,
            ),
            quality_score=QualityScoreResult(
                score=self.score,
                uncertainty_band=8.0,
                breakdown=RubricBreakdown(relevance=13, concepts=25, depth=10, structure=14),
            ),
            next_move_hint=NextMoveHint(
                action=action,  # type: ignore[arg-type]
                target_concept_id=target if action == "clarify" else None,
            ),
        )


def _settings(tmp_path: Path) -> Settings:
    return Settings(
        database_url=f"sqlite:///{tmp_path / 'sessions_test.db'}",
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
        json={"name": "Student", "email": email, "password": "strongpassword123"},
    )
    assert r.status_code == 201
    token = r.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}, token


def test_consent_required_and_live_mock_no_score_leak(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path), evaluator=_StubEvaluator(score=62.0, action="advance"))
    with TestClient(app) as client:
        headers, _tok = _register(client, "alice@example.com")

        bad = client.post(
            "/sessions",
            headers=headers,
            json={"consent_acknowledged": False, "duration_minutes": 15},
        )
        assert bad.status_code == 400

        created = client.post(
            "/sessions",
            headers=headers,
            json={
                "role": "data_scientist",
                "difficulty": "easy",
                "duration_minutes": 15,
                "mode": "live_mock",
                "consent_acknowledged": True,
                "consent_save_transcript": False,
            },
        )
        assert created.status_code == 201
        sid = created.json()["session"]["session_id"]
        assert created.json()["session"]["questions_planned"] == 4

        # Answer turn in live_mock -> MUST hide numeric scores & NOT store transcript!
        ans = client.post(
            f"/sessions/{sid}/answers",
            headers=headers,
            json={"answer_text": "My secret unconsented answer text."},
        )
        assert ans.status_code == 200
        assert ans.json()["practice_feedback"] is None

        # Cannot peek at report while live_mock is still in_progress
        assert client.get(f"/sessions/{sid}/report", headers=headers).status_code == 409

        # Owner isolation: Bob cannot read Alice's session
        bob_headers, _ = _register(client, "bob@example.com")
        assert client.get(f"/sessions/{sid}", headers=bob_headers).status_code == 404

        # Confirm transcript stored as NULL in database
        with app.state.session_factory() as db:
            row = db.scalar(select(InterviewResponse))
            assert row is not None
            assert row.transcript is None
            assert row.quality_score == 62.0

        # End early -> full report + TopicPerformance + weak-topic Recommendation generated
        ended = client.post(f"/sessions/{sid}/end", headers=headers)
        assert ended.status_code == 200
        rep = ended.json()
        assert rep["session_status"] == "ended_user"
        assert rep["overall_score"] == 62.0
        assert rep["turns"][0]["transcript"] is None
        assert len(client.get("/performance/topics", headers=headers).json()) == 1
        assert len(client.get("/recommendations", headers=headers).json()) >= 1


def test_practice_mode_returns_live_feedback_and_opt_in_transcript(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path), evaluator=_StubEvaluator(score=68.0, action="clarify"))
    with TestClient(app) as client:
        headers, _ = _register(client, "prac@example.com")
        sid = client.post(
            "/sessions",
            headers=headers,
            json={
                "role": "data_scientist",
                "difficulty": "medium",
                "duration_minutes": 15,
                "mode": "practice",
                "consent_acknowledged": True,
                "consent_save_transcript": True,
            },
        ).json()["session"]["session_id"]

        ans = client.post(
            f"/sessions/{sid}/answers",
            headers=headers,
            json={"answer_text": "Opted-in transcript answer."},
        )
        assert ans.status_code == 200
        fb = ans.json()["practice_feedback"]
        assert fb is not None
        assert fb["quality_score"] == 68.0

        rep = client.get(f"/sessions/{sid}/report", headers=headers)
        assert rep.status_code == 200
        assert rep.json()["turns"][0]["transcript"] == "Opted-in transcript answer."


def test_five_warning_policy_live_mock_vs_practice(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path), evaluator=_StubEvaluator(score=70.0, action="advance"))
    with TestClient(app) as client:
        headers, _ = _register(client, "focus@example.com")

        # Live mock: neutral events do NOT count; 5th tab/blur pauses session
        sid = client.post(
            "/sessions",
            headers=headers,
            json={
                "role": "data_scientist",
                "mode": "live_mock",
                "focus_policy": "five_warning_pause",
                "consent_acknowledged": True,
            },
        ).json()["session"]["session_id"]

        client.post(
            f"/sessions/{sid}/answers", headers=headers, json={"answer_text": "Good start."}
        )
        noise = client.post(
            f"/sessions/{sid}/focus-events",
            headers=headers,
            json={"event_type": "background_noise"},
        ).json()
        assert noise["counted_as_warning"] is False
        assert noise["warning_count"] == 0

        mic = client.post(
            f"/sessions/{sid}/focus-events",
            headers=headers,
            json={"event_type": "mic_disconnected"},
        ).json()
        assert mic["counted_as_warning"] is False

        for expected_n in range(1, 5):
            r = client.post(
                f"/sessions/{sid}/focus-events",
                headers=headers,
                json={"event_type": "tab_hidden"},
            ).json()
            assert r["warning_count"] == expected_n
            assert r["session_status"] == "in_progress"

        fifth = client.post(
            f"/sessions/{sid}/focus-events",
            headers=headers,
            json={"event_type": "window_blur"},
        ).json()
        assert fifth["warning_count"] == 5
        assert fifth["policy_action"] == "pause_limit"
        assert fifth["session_status"] == "ended_focus_limit"

        # Partial report preserved after 5th warning!
        rep = client.get(f"/sessions/{sid}/report", headers=headers)
        assert rep.status_code == 200
        assert rep.json()["focus_report"]["warning_count"] == 5
        assert rep.json()["questions_attempted"] == 1

        # Practice mode: 5th warning stays warn_only
        psid = client.post(
            "/sessions",
            headers=headers,
            json={"role": "data_scientist", "mode": "practice", "consent_acknowledged": True},
        ).json()["session"]["session_id"]
        for _ in range(5):
            last = client.post(
                f"/sessions/{psid}/focus-events",
                headers=headers,
                json={"event_type": "tab_hidden"},
            ).json()
        assert last["policy_action"] == "warn_only"
        assert last["session_status"] == "in_progress"


def test_websocket_interview_flow_and_auth_rejection(tmp_path: Path) -> None:
    app = create_app(_settings(tmp_path), evaluator=_StubEvaluator(score=85.0, action="advance"))
    with TestClient(app) as client:
        headers, token = _register(client, "ws@example.com")
        sid = client.post(
            "/sessions",
            headers=headers,
            json={"role": "data_scientist", "duration_minutes": 15, "consent_acknowledged": True},
        ).json()["session"]["session_id"]

        with pytest.raises(Exception):  # noqa: B017
            with client.websocket_connect(f"/ws/interview/{sid}?token=invalid"):
                pass

        with client.websocket_connect(f"/ws/interview/{sid}?token={token}") as ws:
            ws.send_json({"type": "ping"})
            assert ws.receive_json() == {"type": "pong"}

            ws.send_json({"type": "answer", "answer_text": "Solid verbal explanation."})
            turn_msg = ws.receive_json()
            assert turn_msg["type"] == "turn"
            assert turn_msg["payload"]["questions_answered"] == 1

            ws.send_json({"type": "focus_event", "event_type": "tab_hidden"})
            f_msg = ws.receive_json()
            assert f_msg["type"] == "focus"
            assert f_msg["payload"]["warning_count"] == 1

            ws.send_json({"type": "end"})
            rep_msg = ws.receive_json()
            assert rep_msg["type"] == "report"
            assert rep_msg["payload"]["overall_score"] == 85.0


@pytest.mark.skipif(
    not (ARTIFACT_DIR / "metadata.json").exists(),
    reason="Stage 1 artifacts not built yet.",
)
def test_live_session_with_real_prepmate_evaluator(tmp_path: Path) -> None:
    # evaluator=None triggers lazy loading of the real packaged PrepMateEvaluator!
    app = create_app(_settings(tmp_path), evaluator=None)
    with TestClient(app) as client:
        headers, _ = _register(client, "real@example.com")
        sid = client.post(
            "/sessions",
            headers=headers,
            json={
                "role": "data_scientist",
                "difficulty": "easy",
                "duration_minutes": 15,
                "mode": "live_mock",
                "consent_acknowledged": True,
                "consent_save_transcript": True,
            },
        ).json()["session"]["session_id"]

        ans = client.post(
            f"/sessions/{sid}/answers",
            headers=headers,
            json={"answer_text": "Sorry, I don't know this topic yet."},
        )
        assert ans.status_code == 200
        assert ans.json()["interviewer_intent"] == "follow_up_scaffold"

        rep = client.post(f"/sessions/{sid}/end", headers=headers)
        assert rep.status_code == 200
        assert rep.json()["overall_score"] <= 5.0
        assert rep.json()["turns"][0]["model_version"] == "ml_eval-v1.1-starter"
