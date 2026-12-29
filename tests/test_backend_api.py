"""API tests for Phase 2.1 FastAPI auth, catalog, answer-key safety, and privacy deletion."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
from sqlalchemy import select

from backend.config import Settings
from backend.main import create_app
from backend.models import FocusEvent, InterviewResponse, InterviewSession

ROOT = Path(__file__).resolve().parents[1]


def _make_client(tmp_path: Path) -> tuple[TestClient, object]:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'test_prepmate.db'}",
        jwt_secret_key="test-secret-only-not-for-prod-1234567890",
        jwt_algorithm="HS256",
        access_token_expire_minutes=30,
        cors_origins=["http://localhost:5173"],
        llm_api_base_url="",
        llm_api_key="",
        llm_model="",
        questions_seed_path=ROOT / "data" / "processed" / "questions_ds_v2.jsonl",
    )
    app = create_app(settings)
    return TestClient(app), app


def test_health_roles_and_answer_key_safe_questions(tmp_path: Path) -> None:
    client, _app = _make_client(tmp_path)
    with client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["database"] == "connected"

        roles = client.get("/roles")
        assert roles.status_code == 200
        role_map = {r["role_name"]: r["question_count"] for r in roles.json()}
        assert set(role_map.keys()) == {"data_scientist", "sde", "ai_engineer", "ml_engineer"}
        assert role_map["data_scientist"] == 56

        qs = client.get("/questions", params={"role": "data_scientist", "topic": "python"})
        assert qs.status_code == 200
        items = qs.json()
        assert len(items) == 4
        # Security guarantee: never leak reference answers or expected concepts!
        for item in items:
            assert "reference_answer" not in item
            assert "expected_concepts" not in item


def test_register_login_me_and_duplicate_conflict(tmp_path: Path) -> None:
    client, _app = _make_client(tmp_path)
    with client:
        r1 = client.post(
            "/auth/register",
            json={"name": "Asha", "email": "asha@example.com", "password": "strongpassword123"},
        )
        assert r1.status_code == 201
        token = r1.json()["access_token"]

        dup = client.post(
            "/auth/register",
            json={"name": "Asha", "email": "ASHA@example.com", "password": "strongpassword123"},
        )
        assert dup.status_code == 409

        bad_pw = client.post(
            "/auth/login",
            json={"email": "asha@example.com", "password": "wrong"},
        )
        assert bad_pw.status_code == 401

        good_login = client.post(
            "/auth/login",
            json={"email": "asha@example.com", "password": "strongpassword123"},
        )
        assert good_login.status_code == 200

        unauth = client.get("/auth/me")
        assert unauth.status_code == 401

        me = client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
        assert me.status_code == 200
        assert me.json()["email"] == "asha@example.com"


def test_privacy_transcript_wipe_and_account_cascade_delete(tmp_path: Path) -> None:
    client, app = _make_client(tmp_path)
    with client:
        reg = client.post(
            "/auth/register",
            json={"name": "Ravi", "email": "ravi@example.com", "password": "strongpassword123"},
        )
        token = reg.json()["access_token"]
        user_id = reg.json()["user"]["user_id"]
        headers = {"Authorization": f"Bearer {token}"}

        # Seed a mock session, saved opt-in transcript, and focus warning directly
        with app.state.session_factory() as db:  # type: ignore[attr-defined]
            role_id = client.get("/roles").json()[0]["role_id"]
            sess = InterviewSession(
                user_id=user_id,
                role_id=role_id,
                difficulty="medium",
                duration_minutes=30,
                consent_save_transcript=True,
                warning_count=1,
            )
            db.add(sess)
            db.flush()
            db.add(
                InterviewResponse(
                    session_id=sess.session_id,
                    question_id="ds_py_001",
                    turn_index=0,
                    interviewer_prompt="Difference between list and tuple?",
                    transcript="Lists are mutable and tuples are immutable.",
                    relevance_score=0.95,
                    similarity_score=0.80,
                    concept_coverage=0.75,
                    quality_score=82.0,
                    evaluation_json={"score": 82.0},
                    model_version="ml_eval-v1.1-starter",
                )
            )
            db.add(
                FocusEvent(
                    session_id=sess.session_id,
                    event_type="visibility_hidden",
                    warning_number=1,
                )
            )
            db.commit()

        # 1. Wipe transcripts only -> numeric score stays!
        wipe = client.delete("/account/transcripts", headers=headers)
        assert wipe.status_code == 200
        assert wipe.json()["transcripts_cleared"] == 1
        with app.state.session_factory() as db:  # type: ignore[attr-defined]
            resp = db.scalar(select(InterviewResponse))
            assert resp is not None
            assert resp.transcript is None
            assert resp.quality_score == 82.0

        # 2. Delete entire account -> cascades wipe sessions, responses, and focus events!
        deleted = client.delete("/account/data", headers=headers)
        assert deleted.status_code == 200
        assert deleted.json()["user_deleted"] is True

        assert client.get("/auth/me", headers=headers).status_code == 401
        with app.state.session_factory() as db:  # type: ignore[attr-defined]
            assert db.scalars(select(InterviewSession)).all() == []
            assert db.scalars(select(InterviewResponse)).all() == []
            assert db.scalars(select(FocusEvent)).all() == []
