"""PrepMate Phase 2.1 FastAPI application (auth, question catalog, privacy deletion).

Live WebSocket / session interview routes are added next in Phase 2.2.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Generator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from sqlalchemy import func, select, update
from sqlalchemy.orm import Session

from backend.api_schemas import (
    AuthResponse,
    DeletionResponse,
    LoginRequest,
    PublicQuestionOut,
    RegisterRequest,
    RoleOut,
    UserOut,
)
from backend.config import Settings, get_settings
from backend.database import Base, create_db_engine, create_session_factory, yield_session
from backend.models import InterviewResponse, InterviewSession, QuestionRecord, Role, User
from backend.routes_sessions import build_sessions_router
from backend.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from backend.seed import seed_roles_and_questions
from backend.services import EvaluatorProtocol
from backend.voice import FasterWhisperProvider, STTProvider
from interview_engine.engine import AIInterviewEngine, OpenAICompatibleLLMProvider

bearer_scheme = HTTPBearer(auto_error=False)


def _build_interview_engine(cfg: Settings) -> AIInterviewEngine:
    if cfg.llm_api_base_url and cfg.llm_api_key and cfg.llm_model:
        provider = OpenAICompatibleLLMProvider(
            base_url=cfg.llm_api_base_url,
            api_key=cfg.llm_api_key,
            model=cfg.llm_model,
        )
        return AIInterviewEngine(llm_provider=provider)
    return AIInterviewEngine(llm_provider=None)


def create_app(
    settings: Settings | None = None,
    evaluator: EvaluatorProtocol | None = None,
    stt_provider: STTProvider | None = None,
) -> FastAPI:
    cfg = settings or get_settings()
    engine = create_db_engine(cfg.database_url)
    session_factory = create_session_factory(engine)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncGenerator[None, None]:
        Base.metadata.create_all(bind=engine)
        seed_paths = (cfg.questions_seed_path, *cfg.extra_question_seed_paths)
        with session_factory() as db:
            seed_roles_and_questions(db, seed_paths)
        yield
        engine.dispose()

    app = FastAPI(
        title="PrepMate API",
        version="0.3.0",
        description="Live ML-powered technical mock interview platform backend.",
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Expose shared singletons on app.state (evaluator & Whisper lazy-load if needed)
    app.state.settings = cfg
    app.state.engine = engine
    app.state.session_factory = session_factory
    app.state.evaluator = evaluator
    app.state.stt_provider = stt_provider or FasterWhisperProvider()
    app.state.interview_engine = _build_interview_engine(cfg)

    def get_db() -> Generator[Session, None, None]:
        yield from yield_session(session_factory)

    def get_current_user(
        creds: HTTPAuthorizationCredentials | None = Depends(bearer_scheme),
        db: Session = Depends(get_db),
    ) -> User:
        if creds is None or creds.scheme.lower() != "bearer":
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Authentication required.",
            )
        user_id = decode_access_token(creds.credentials, cfg)
        if not user_id:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or expired token.",
            )
        user = db.get(User, user_id)
        if user is None:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="User account not found.",
            )
        return user

    @app.get("/health")
    def health(db: Session = Depends(get_db)) -> dict[str, str]:
        db.execute(select(1))
        return {"status": "ok", "database": "connected", "version": app.version}

    @app.post("/auth/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
    def register(payload: RegisterRequest, db: Session = Depends(get_db)) -> AuthResponse:
        normalized_email = str(payload.email).strip().lower()
        existing = db.scalar(select(User).where(User.email == normalized_email))
        if existing is not None:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail="An account with this email already exists.",
            )
        user = User(
            name=payload.name.strip(),
            email=normalized_email,
            password_hash=hash_password(payload.password),
        )
        db.add(user)
        db.commit()
        db.refresh(user)
        token = create_access_token(user.user_id, cfg)
        return AuthResponse(
            access_token=token,
            expires_in_minutes=cfg.access_token_expire_minutes,
            user=UserOut.model_validate(user),
        )

    @app.post("/auth/login", response_model=AuthResponse)
    def login(payload: LoginRequest, db: Session = Depends(get_db)) -> AuthResponse:
        normalized_email = str(payload.email).strip().lower()
        user = db.scalar(select(User).where(User.email == normalized_email))
        if user is None or not verify_password(payload.password, user.password_hash):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid email or password.",
            )
        token = create_access_token(user.user_id, cfg)
        return AuthResponse(
            access_token=token,
            expires_in_minutes=cfg.access_token_expire_minutes,
            user=UserOut.model_validate(user),
        )

    @app.get("/auth/me", response_model=UserOut)
    def me(current_user: User = Depends(get_current_user)) -> UserOut:
        return UserOut.model_validate(current_user)

    @app.get("/roles", response_model=list[RoleOut])
    def list_roles(db: Session = Depends(get_db)) -> list[RoleOut]:
        rows = db.execute(
            select(
                Role.role_id,
                Role.role_name,
                Role.display_name,
                func.count(QuestionRecord.question_id),
            )
            .outerjoin(QuestionRecord, QuestionRecord.role_id == Role.role_id)
            .group_by(Role.role_id, Role.role_name, Role.display_name)
            .order_by(Role.role_name)
        ).all()
        return [
            RoleOut(
                role_id=r_id,
                role_name=r_name,
                display_name=d_name,
                question_count=int(cnt),
            )
            for r_id, r_name, d_name, cnt in rows
        ]

    @app.get("/questions", response_model=list[PublicQuestionOut])
    def list_questions(
        role: str | None = Query(default=None),
        topic: str | None = Query(default=None),
        difficulty: str | None = Query(default=None),
        db: Session = Depends(get_db),
    ) -> list[PublicQuestionOut]:
        stmt = (
            select(QuestionRecord, Role.role_name)
            .join(Role, Role.role_id == QuestionRecord.role_id)
            .order_by(QuestionRecord.topic, QuestionRecord.question_id)
        )
        if role:
            stmt = stmt.where(Role.role_name == role.strip().lower())
        if topic:
            stmt = stmt.where(QuestionRecord.topic == topic.strip().lower())
        if difficulty:
            stmt = stmt.where(QuestionRecord.difficulty == difficulty.strip().lower())

        rows = db.execute(stmt).all()
        return [
            PublicQuestionOut(
                question_id=q.question_id,
                role=role_name,
                topic=q.topic,
                difficulty=q.difficulty,
                question_text=q.question_text,
            )
            for q, role_name in rows
        ]

    @app.delete("/account/transcripts", response_model=DeletionResponse)
    def delete_my_transcripts(
        current_user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> DeletionResponse:
        """Clear saved candidate transcripts while preserving numeric performance scores."""
        user_sessions = select(InterviewSession.session_id).where(
            InterviewSession.user_id == current_user.user_id
        )
        result = db.execute(
            update(InterviewResponse)
            .where(
                InterviewResponse.session_id.in_(user_sessions),
                InterviewResponse.transcript.is_not(None),
            )
            .values(transcript=None)
        )
        db.commit()
        return DeletionResponse(
            status="transcripts_cleared",
            transcripts_cleared=int(result.rowcount or 0),
        )

    @app.delete("/account/data", response_model=DeletionResponse)
    def delete_my_account(
        current_user: User = Depends(get_current_user),
        db: Session = Depends(get_db),
    ) -> DeletionResponse:
        """Hard cascade-delete user profile and all interview/focus/recommendation data."""
        db.delete(current_user)
        db.commit()
        return DeletionResponse(status="account_deleted", user_deleted=True)

    app.include_router(build_sessions_router(get_db, get_current_user))
    return app


app = create_app()
