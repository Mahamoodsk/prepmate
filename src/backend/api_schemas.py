"""Pydantic request/response DTOs for PrepMate's Phase 2.1 FastAPI endpoints."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field


class RegisterRequest(BaseModel):
    name: str = Field(..., min_length=2, max_length=120)
    email: EmailStr
    password: str = Field(..., min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: EmailStr
    password: str = Field(..., min_length=1, max_length=128)


class UserOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    user_id: str
    name: str
    email: str
    created_at: datetime


class AuthResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    expires_in_minutes: int
    user: UserOut


class RoleOut(BaseModel):
    role_id: str
    role_name: str
    display_name: str
    question_count: int


class PublicQuestionOut(BaseModel):
    """Candidate-safe question DTO (never leaks reference_answer or expected_concepts)."""

    question_id: str
    role: str
    topic: str
    difficulty: str
    question_text: str


class DeletionResponse(BaseModel):
    status: str
    transcripts_cleared: int | None = None
    user_deleted: bool = False


class CreateSessionRequest(BaseModel):
    role: Literal["data_scientist", "sde", "ai_engineer", "ml_engineer"] = "data_scientist"
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    duration_minutes: int = Field(default=30, ge=5, le=90)
    mode: Literal["live_mock", "practice"] = "live_mock"
    focus_policy: Literal["five_warning_pause", "five_warning_strict", "warn_only"] = (
        "five_warning_pause"
    )
    consent_acknowledged: bool = Field(
        ...,
        description="User explicitly acknowledged privacy notice and focus policy before starting.",
    )
    consent_save_transcript: bool = Field(
        default=False,
        description="If False, raw answer transcripts are discarded and stored as NULL.",
    )
    consent_version: str = Field(default="v1.0", max_length=24)


class SessionStateOut(BaseModel):
    session_id: str
    role: str
    difficulty: str
    duration_minutes: int
    mode: str
    focus_policy: str
    consent_save_transcript: bool
    session_status: str
    warning_count: int
    max_warnings: int = 5
    questions_planned: int
    questions_answered: int
    current_question_index: int
    current_question_id: str | None
    last_interviewer_prompt: str | None
    start_time: datetime
    end_time: datetime | None


class SessionCreatedResponse(BaseModel):
    session: SessionStateOut
    greeting: str
    opening_question: str
    interviewer_name: str = "Maya"


class VoiceMetricsInput(BaseModel):
    """Client-side timing indicators only (never includes raw audio)."""

    input_mode: Literal["text", "voice_browser_stt", "voice_whisper_transient"] = "text"
    duration_seconds: float | None = Field(default=None, ge=0.0, le=3600.0)
    pause_count: int = Field(default=0, ge=0, le=500)
    longest_pause_seconds: float = Field(default=0.0, ge=0.0, le=600.0)


class SubmitAnswerRequest(BaseModel):
    answer_text: str = Field(..., min_length=1, max_length=5000)
    voice_metrics: VoiceMetricsInput | None = None


class PracticeFeedbackOut(BaseModel):
    """Returned ONLY in practice mode during an active interview."""

    relevance_label: str
    coverage_ratio: float
    quality_score: float
    missing_concepts: list[str]
    contradicted_concepts: list[str]


class SubmitAnswerResponse(BaseModel):
    session_id: str
    turn_index: int
    session_status: str
    interviewer_utterance: str
    interviewer_intent: str
    questions_answered: int
    questions_planned: int
    current_question_id: str | None
    active_difficulty: str | None = None
    # Strictly None during live_mock mode so mid-interview scores never leak!
    practice_feedback: PracticeFeedbackOut | None = None
    adaptive_note: str | None = None
    session_completed: bool = False


class TranscriptionResponse(BaseModel):
    transcript: str
    provider: str
    retained: bool = False
    privacy_note: str


class FocusEventRequest(BaseModel):
    event_type: Literal[
        "tab_hidden",
        "window_blur",
        "fullscreen_exit",
        "mic_disconnected",
        "background_noise",
    ]


class FocusEventResponse(BaseModel):
    session_id: str
    event_type: str
    counted_as_warning: bool
    warning_count: int
    max_warnings: int = 5
    severity: Literal["info", "amber", "orange", "red", "limit_reached", "neutral"]
    policy_action: Literal["none", "warn", "warn_only", "pause_limit", "end_limit"]
    message: str
    session_status: str


class FocusEventOut(BaseModel):
    event_type: str
    warning_number: int
    event_timestamp: datetime


class TopicBreakdownOut(BaseModel):
    topic: str
    average_score: float
    questions_attempted: int


class TurnReportOut(BaseModel):
    turn_index: int
    question_id: str
    topic: str
    turn_type: str
    interviewer_prompt: str
    transcript: str | None
    relevance_score: float
    similarity_score: float
    concept_coverage: float
    quality_score: float
    model_version: str
    missed_concepts: list[str]
    contradicted_concepts: list[str]


class RecommendationOut(BaseModel):
    recommendation_id: str | None = None
    recommended_topic: str
    recommended_question: str
    recommendation_reason: str


class SessionReportOut(BaseModel):
    session_id: str
    role: str
    difficulty: str
    mode: str
    session_status: str
    start_time: datetime
    end_time: datetime | None
    duration_seconds: int | None
    overall_score: float | None
    questions_planned: int
    questions_attempted: int
    technical_assessment: dict[str, Any]
    communication_indicators: dict[str, Any]
    focus_report: dict[str, Any]
    recommendations: list[RecommendationOut]
    turns: list[TurnReportOut]
