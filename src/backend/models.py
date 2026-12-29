"""PostgreSQL-ready ORM schema for PrepMate (with SQLite JSON compatibility for local dev).

Key privacy & data-governance choices built into the schema:
- `interview_responses.transcript` is NULLABLE and stays NULL unless the user explicitly
  opts into `consent_save_transcript` on the session.
- Hard cascade deletes (`ON DELETE CASCADE`) ensure `DELETE /account/data` removes all
  sessions, responses, focus events, topic mastery rows, and recommendations.
- Raw audio and video columns do NOT exist anywhere in the schema.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    JSON,
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.database import Base

# Uses native JSONB in PostgreSQL and standard JSON in SQLite for zero-friction dev/tests.
JsonType = JSON().with_variant(JSONB(), "postgresql")


def _utcnow() -> datetime:
    return datetime.now(UTC)


def _new_id() -> str:
    return str(uuid.uuid4())


class User(Base):
    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    name: Mapped[str] = mapped_column(String(120), nullable=False)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True, nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    sessions: Mapped[list[InterviewSession]] = relationship(
        back_populates="user", cascade="all, delete-orphan", passive_deletes=True
    )
    topic_performances: Mapped[list[TopicPerformance]] = relationship(
        back_populates="user", cascade="all, delete-orphan", passive_deletes=True
    )
    recommendations: Mapped[list[Recommendation]] = relationship(
        back_populates="user", cascade="all, delete-orphan", passive_deletes=True
    )


class Role(Base):
    __tablename__ = "roles"

    role_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    role_name: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    display_name: Mapped[str] = mapped_column(String(120), nullable=False)

    questions: Mapped[list[QuestionRecord]] = relationship(back_populates="role")


class QuestionRecord(Base):
    __tablename__ = "questions"

    question_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    role_id: Mapped[str] = mapped_column(String(36), ForeignKey("roles.role_id"), nullable=False)
    topic: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    difficulty: Mapped[str] = mapped_column(String(16), index=True, nullable=False)
    question_text: Mapped[str] = mapped_column(Text, nullable=False)
    reference_answer: Mapped[str] = mapped_column(Text, nullable=False)
    expected_concepts: Mapped[list[dict[str, Any]]] = mapped_column(JsonType, nullable=False)
    source: Mapped[str] = mapped_column(String(120), default="original", nullable=False)
    source_url: Mapped[str | None] = mapped_column(String(500), nullable=True)

    role: Mapped[Role] = relationship(back_populates="questions")


class InterviewSession(Base):
    __tablename__ = "interview_sessions"

    session_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.user_id", ondelete="CASCADE"), index=True, nullable=False
    )
    role_id: Mapped[str] = mapped_column(String(36), ForeignKey("roles.role_id"), nullable=False)
    difficulty: Mapped[str] = mapped_column(String(16), nullable=False)
    duration_minutes: Mapped[int] = mapped_column(Integer, nullable=False)
    mode: Mapped[str] = mapped_column(String(24), default="live_mock", nullable=False)
    focus_policy: Mapped[str] = mapped_column(
        String(32), default="five_warning_pause", nullable=False
    )
    consent_version: Mapped[str] = mapped_column(String(24), default="v1.0", nullable=False)
    consent_save_transcript: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    warning_count: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    overall_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    session_status: Mapped[str] = mapped_column(String(32), default="in_progress", nullable=False)
    # Persisted interview plan & turn state so sessions survive server restarts cleanly.
    plan_question_ids: Mapped[list[str]] = mapped_column(JsonType, default=list, nullable=False)
    current_question_index: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    current_question_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    follow_ups_asked: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    last_interviewer_prompt: Mapped[str | None] = mapped_column(Text, nullable=True)
    start_time: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)
    end_time: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    user: Mapped[User] = relationship(back_populates="sessions")
    responses: Mapped[list[InterviewResponse]] = relationship(
        back_populates="session", cascade="all, delete-orphan", passive_deletes=True
    )
    focus_events: Mapped[list[FocusEvent]] = relationship(
        back_populates="session", cascade="all, delete-orphan", passive_deletes=True
    )


class InterviewResponse(Base):
    __tablename__ = "interview_responses"

    response_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("interview_sessions.session_id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    question_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("questions.question_id"), nullable=False
    )
    parent_question_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    turn_type: Mapped[str] = mapped_column(String(24), default="main", nullable=False)
    turn_index: Mapped[int] = mapped_column(Integer, nullable=False)
    interviewer_prompt: Mapped[str] = mapped_column(Text, nullable=False)
    # Nullable by design: stays NULL unless session.consent_save_transcript is True.
    transcript: Mapped[str | None] = mapped_column(Text, nullable=True)
    relevance_score: Mapped[float] = mapped_column(Float, nullable=False)
    similarity_score: Mapped[float] = mapped_column(Float, nullable=False)
    concept_coverage: Mapped[float] = mapped_column(Float, nullable=False)
    quality_score: Mapped[float] = mapped_column(Float, nullable=False)
    evaluation_json: Mapped[dict[str, Any]] = mapped_column(JsonType, nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    session: Mapped[InterviewSession] = relationship(back_populates="responses")


class FocusEvent(Base):
    __tablename__ = "focus_events"

    event_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    session_id: Mapped[str] = mapped_column(
        String(36),
        ForeignKey("interview_sessions.session_id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    event_type: Mapped[str] = mapped_column(String(48), nullable=False)
    warning_number: Mapped[int] = mapped_column(Integer, nullable=False)
    event_timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    session: Mapped[InterviewSession] = relationship(back_populates="focus_events")


class TopicPerformance(Base):
    __tablename__ = "topic_performance"
    __table_args__ = (UniqueConstraint("user_id", "topic", name="uq_user_topic"),)

    performance_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.user_id", ondelete="CASCADE"), index=True, nullable=False
    )
    topic: Mapped[str] = mapped_column(String(64), nullable=False)
    average_score: Mapped[float] = mapped_column(Float, nullable=False)
    questions_attempted: Mapped[int] = mapped_column(Integer, nullable=False)

    user: Mapped[User] = relationship(back_populates="topic_performances")


class Recommendation(Base):
    __tablename__ = "recommendations"

    recommendation_id: Mapped[str] = mapped_column(String(36), primary_key=True, default=_new_id)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("users.user_id", ondelete="CASCADE"), index=True, nullable=False
    )
    recommended_topic: Mapped[str] = mapped_column(String(64), nullable=False)
    recommended_question: Mapped[str] = mapped_column(Text, nullable=False)
    recommendation_reason: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow)

    user: Mapped[User] = relationship(back_populates="recommendations")
