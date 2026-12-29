"""REST and WebSocket routes for live PrepMate interview sessions (Phase 2.2)."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.api_schemas import (
    CreateSessionRequest,
    FocusEventRequest,
    FocusEventResponse,
    RecommendationOut,
    SessionCreatedResponse,
    SessionReportOut,
    SessionStateOut,
    SubmitAnswerRequest,
    SubmitAnswerResponse,
    TopicBreakdownOut,
    TranscriptionResponse,
)
from backend.models import InterviewSession, Recommendation, Role, TopicPerformance, User
from backend.security import decode_access_token
from backend.services import (
    EvaluatorProtocol,
    apply_focus_event,
    build_session_report,
    build_session_state,
    finalize_session,
    process_answer_turn,
    record_to_question,
    select_question_plan,
)
from backend.voice import ALLOWED_AUDIO_TYPES, MAX_AUDIO_BYTES, STTUnavailableError
from interview_engine.engine import AIInterviewEngine, InterviewState


def _get_owned_session(db: Session, session_id: str, user_id: str) -> tuple[InterviewSession, str]:
    sess = db.get(InterviewSession, session_id)
    if sess is None or sess.user_id != user_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Session not found.")
    role = db.get(Role, sess.role_id)
    return sess, (role.role_name if role else "data_scientist")


def build_sessions_router(
    get_db: Callable[..., Any],
    get_current_user: Callable[..., Any],
) -> APIRouter:
    router = APIRouter(tags=["sessions"])

    def _get_evaluator(request: Request) -> EvaluatorProtocol:
        ev = getattr(request.app.state, "evaluator", None)
        if ev is None:
            from ml_eval.evaluator import PrepMateEvaluator

            ev = PrepMateEvaluator()
            request.app.state.evaluator = ev
        return ev

    def _get_engine(request: Request) -> AIInterviewEngine:
        return request.app.state.interview_engine

    @router.post(
        "/sessions",
        response_model=SessionCreatedResponse,
        status_code=status.HTTP_201_CREATED,
    )
    def create_session(
        payload: CreateSessionRequest,
        request: Request,
        current_user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> SessionCreatedResponse:
        if not payload.consent_acknowledged:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Privacy notice and five-warning focus policy must be acknowledged.",
            )
        role = db.scalar(select(Role).where(Role.role_name == payload.role))
        if role is None:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Role not found.")

        weak_rows = list(
            db.scalars(
                select(TopicPerformance)
                .where(
                    TopicPerformance.user_id == current_user.user_id,
                    TopicPerformance.average_score < 75.0,
                )
                .order_by(TopicPerformance.average_score.asc())
            ).all()
        )
        weak_topics = [r.topic for r in weak_rows]

        plan_recs = select_question_plan(
            db=db,
            role_id=role.role_id,
            difficulty=payload.difficulty,
            duration_minutes=payload.duration_minutes,
            weak_topics=weak_topics,
        )
        if not plan_recs:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"No questions seeded yet for role '{payload.role}'.",
            )

        engine = _get_engine(request)
        state = InterviewState(
            role=payload.role,
            difficulty=payload.difficulty,
            mode=payload.mode,
        )
        greeting_turn = engine.build_greeting(state)
        opening_q = record_to_question(plan_recs[0], payload.role)
        opening_turn = engine.build_opening_question(state, opening_q)

        sess = InterviewSession(
            user_id=current_user.user_id,
            role_id=role.role_id,
            difficulty=payload.difficulty,
            duration_minutes=payload.duration_minutes,
            mode=payload.mode,
            focus_policy=payload.focus_policy,
            consent_version=payload.consent_version,
            consent_save_transcript=payload.consent_save_transcript,
            plan_question_ids=[r.question_id for r in plan_recs],
            current_question_index=0,
            current_question_id=plan_recs[0].question_id,
            follow_ups_asked=0,
            last_interviewer_prompt=opening_turn.utterance,
        )
        db.add(sess)
        db.commit()
        db.refresh(sess)

        return SessionCreatedResponse(
            session=build_session_state(db, sess, payload.role),
            greeting=greeting_turn.utterance,
            opening_question=opening_turn.utterance,
            interviewer_name=state.interviewer_name,
        )

    @router.get("/sessions", response_model=list[SessionStateOut])
    def list_sessions(
        current_user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> list[SessionStateOut]:
        sessions = list(
            db.scalars(
                select(InterviewSession)
                .where(InterviewSession.user_id == current_user.user_id)
                .order_by(InterviewSession.start_time.desc())
            ).all()
        )
        role_map = {r.role_id: r.role_name for r in db.scalars(select(Role)).all()}
        return [
            build_session_state(db, s, role_map.get(s.role_id, "data_scientist")) for s in sessions
        ]

    @router.get("/sessions/{session_id}", response_model=SessionStateOut)
    def get_session(
        session_id: str,
        current_user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> SessionStateOut:
        sess, role_name = _get_owned_session(db, session_id, current_user.user_id)
        return build_session_state(db, sess, role_name)

    @router.post("/sessions/{session_id}/answers", response_model=SubmitAnswerResponse)
    def submit_answer(
        session_id: str,
        payload: SubmitAnswerRequest,
        request: Request,
        current_user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> SubmitAnswerResponse:
        sess, role_name = _get_owned_session(db, session_id, current_user.user_id)
        if sess.session_status != "in_progress":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=f"Session is already '{sess.session_status}'.",
            )
        return process_answer_turn(
            db=db,
            sess=sess,
            role_name=role_name,
            answer_text=payload.answer_text,
            evaluator=_get_evaluator(request),
            engine=_get_engine(request),
            voice_metrics=payload.voice_metrics,
        )

    @router.get("/voice/status")
    def voice_status(request: Request) -> dict[str, object]:
        provider = getattr(request.app.state, "stt_provider", None)
        whisper_ready = False
        provider_name = "browser_fallback_only"
        if provider is not None:
            provider_name = getattr(provider, "name", "custom_stt")
            if provider_name.startswith("faster-whisper"):
                try:
                    import faster_whisper  # noqa: F401

                    whisper_ready = True
                except ImportError:
                    whisper_ready = False
            else:
                whisper_ready = True
        return {
            "transient_whisper_available": whisper_ready,
            "provider": provider_name if whisper_ready else "browser_fallback_only",
            "raw_audio_retained": False,
        }

    @router.post("/voice/transcribe", response_model=TranscriptionResponse)
    async def transcribe_voice(
        request: Request,
        audio: UploadFile = File(...),
        _current_user: User = Depends(get_current_user),
    ) -> TranscriptionResponse:
        """Process audio strictly in RAM and discard bytes immediately after transcription."""
        content_type = (audio.content_type or "application/octet-stream").split(";")[0].strip()
        if content_type not in ALLOWED_AUDIO_TYPES:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=f"Unsupported audio content type '{content_type}'.",
            )
        raw_bytes = await audio.read()
        if not raw_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST, detail="Empty audio upload."
            )
        if len(raw_bytes) > MAX_AUDIO_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail="Audio upload exceeds 10 MB transient limit.",
            )

        provider = getattr(request.app.state, "stt_provider", None)
        try:
            if provider is None:
                raise STTUnavailableError(
                    "Local faster-whisper is not configured on this server. "
                    "Use browser dictation (with vendor disclosure) or text input."
                )
            transcript = provider.transcribe_bytes(raw_bytes)
        except STTUnavailableError as exc:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
            ) from exc
        finally:
            # Drop reference to transient audio bytes immediately after processing
            del raw_bytes
            await audio.close()

        return TranscriptionResponse(
            transcript=transcript.strip(),
            provider=getattr(provider, "name", "transient_stt"),
            retained=False,
            privacy_note="Audio was processed transiently in memory and immediately discarded.",
        )

    @router.post("/sessions/{session_id}/focus-events", response_model=FocusEventResponse)
    def post_focus_event(
        session_id: str,
        payload: FocusEventRequest,
        current_user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> FocusEventResponse:
        sess, _role_name = _get_owned_session(db, session_id, current_user.user_id)
        return apply_focus_event(db, sess, payload.event_type)

    @router.post("/sessions/{session_id}/end", response_model=SessionReportOut)
    def end_session(
        session_id: str,
        current_user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> SessionReportOut:
        sess, _role_name = _get_owned_session(db, session_id, current_user.user_id)
        if sess.session_status == "in_progress":
            finalize_session(db, sess, final_status="ended_user")
        return build_session_report(db, sess)

    @router.get("/sessions/{session_id}/report", response_model=SessionReportOut)
    def get_session_report(
        session_id: str,
        current_user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> SessionReportOut:
        sess, _role_name = _get_owned_session(db, session_id, current_user.user_id)
        if sess.session_status == "in_progress" and sess.mode == "live_mock":
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="Report is available after the live mock interview ends.",
            )
        return build_session_report(db, sess)

    @router.get("/performance/topics", response_model=list[TopicBreakdownOut])
    def get_topic_performance(
        current_user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> list[TopicBreakdownOut]:
        rows = list(
            db.scalars(
                select(TopicPerformance)
                .where(TopicPerformance.user_id == current_user.user_id)
                .order_by(TopicPerformance.average_score.asc())
            ).all()
        )
        return [
            TopicBreakdownOut(
                topic=r.topic,
                average_score=r.average_score,
                questions_attempted=r.questions_attempted,
            )
            for r in rows
        ]

    @router.get("/recommendations", response_model=list[RecommendationOut])
    def get_recommendations(
        current_user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> list[RecommendationOut]:
        rows = list(
            db.scalars(
                select(Recommendation)
                .where(Recommendation.user_id == current_user.user_id)
                .order_by(Recommendation.created_at.desc())
                .limit(12)
            ).all()
        )
        return [
            RecommendationOut(
                recommendation_id=r.recommendation_id,
                recommended_topic=r.recommended_topic,
                recommended_question=r.recommended_question,
                recommendation_reason=r.recommendation_reason,
            )
            for r in rows
        ]

    @router.websocket("/ws/interview/{session_id}")
    async def interview_websocket(websocket: WebSocket, session_id: str) -> None:
        """Live bidirectional channel reusing the exact REST turn & focus services."""
        token = websocket.query_params.get("token", "")
        settings = websocket.app.state.settings
        user_id = decode_access_token(token, settings)
        if not user_id:
            await websocket.close(code=1008)
            return

        session_factory = websocket.app.state.session_factory
        with session_factory() as db:
            sess = db.get(InterviewSession, session_id)
            if sess is None or sess.user_id != user_id:
                await websocket.close(code=1008)
                return

        await websocket.accept()
        try:
            while True:
                data = await websocket.receive_json()
                msg_type = str(data.get("type", ""))
                with session_factory() as db:
                    sess = db.get(InterviewSession, session_id)
                    if sess is None or sess.user_id != user_id:
                        await websocket.send_json({"type": "error", "detail": "Session not found."})
                        break
                    role = db.get(Role, sess.role_id)
                    role_name = role.role_name if role else "data_scientist"

                    if msg_type == "ping":
                        await websocket.send_json({"type": "pong"})
                    elif msg_type == "answer":
                        answer_text = str(data.get("answer_text", "")).strip()
                        if not answer_text:
                            await websocket.send_json(
                                {"type": "error", "detail": "Empty answer_text."}
                            )
                            continue
                        if sess.session_status != "in_progress":
                            await websocket.send_json(
                                {"type": "error", "detail": f"Session is {sess.session_status}."}
                            )
                            continue
                        ev = getattr(websocket.app.state, "evaluator", None)
                        if ev is None:
                            from ml_eval.evaluator import PrepMateEvaluator

                            ev = PrepMateEvaluator()
                            websocket.app.state.evaluator = ev
                        turn = process_answer_turn(
                            db=db,
                            sess=sess,
                            role_name=role_name,
                            answer_text=answer_text,
                            evaluator=ev,
                            engine=websocket.app.state.interview_engine,
                        )
                        await websocket.send_json(
                            {"type": "turn", "payload": turn.model_dump(mode="json")}
                        )
                    elif msg_type == "focus_event":
                        event_type = str(data.get("event_type", ""))
                        res = apply_focus_event(db, sess, event_type)
                        await websocket.send_json(
                            {"type": "focus", "payload": res.model_dump(mode="json")}
                        )
                    elif msg_type == "end":
                        if sess.session_status == "in_progress":
                            finalize_session(db, sess, final_status="ended_user")
                        rep = build_session_report(db, sess)
                        await websocket.send_json(
                            {"type": "report", "payload": rep.model_dump(mode="json")}
                        )
                        break
                    else:
                        await websocket.send_json(
                            {"type": "error", "detail": f"Unknown message type '{msg_type}'."}
                        )
        except WebSocketDisconnect:
            return

    return router
