"""Domain services for PrepMate live interview sessions, focus policy, and reports."""

from __future__ import annotations

import random
from datetime import UTC, datetime
from typing import Any, Protocol

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from backend.api_schemas import (
    FocusEventOut,
    FocusEventResponse,
    PracticeFeedbackOut,
    RecommendationOut,
    SessionReportOut,
    SessionStateOut,
    SubmitAnswerResponse,
    TurnReportOut,
    VoiceMetricsInput,
)
from backend.models import (
    FocusEvent,
    InterviewResponse,
    InterviewSession,
    QuestionRecord,
    Recommendation,
    Role,
    TopicPerformance,
)
from interview_engine.engine import AIInterviewEngine, InterviewState
from ml_eval.schemas import EvaluationSignal, ExpectedConcept, Question

MAX_FOCUS_WARNINGS = 5
WARNING_EVENT_TYPES = frozenset({"tab_hidden", "window_blur"})


class EvaluatorProtocol(Protocol):
    def evaluate(
        self,
        question: Question,
        candidate_answer: str,
        follow_ups_asked: int = 0,
    ) -> EvaluationSignal: ...


def _ensure_utc(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=UTC)


def record_to_question(rec: QuestionRecord, role_name: str) -> Question:
    return Question(
        question_id=rec.question_id,
        role=role_name,  # type: ignore[arg-type]
        topic=rec.topic,
        difficulty=rec.difficulty,  # type: ignore[arg-type]
        question_text=rec.question_text,
        reference_answer=rec.reference_answer,
        expected_concepts=[ExpectedConcept(**c) for c in rec.expected_concepts],
        source=rec.source,
        source_url=rec.source_url,
    )


def plan_size_for_duration(duration_minutes: int) -> int:
    if duration_minutes <= 15:
        return 4
    if duration_minutes <= 30:
        return 6
    if duration_minutes <= 45:
        return 8
    return 10


def select_question_plan(
    db: Session,
    role_id: str,
    difficulty: str,
    duration_minutes: int,
    seed: int | None = None,
    weak_topics: list[str] | None = None,
) -> list[QuestionRecord]:
    """Select topic-diverse questions, prioritizing weak topics from prior sessions."""
    all_qs = list(db.scalars(select(QuestionRecord).where(QuestionRecord.role_id == role_id)).all())
    if not all_qs:
        return []

    target_n = min(plan_size_for_duration(duration_minutes), len(all_qs))
    rng = random.Random(seed)

    diff_rank = {
        "easy": {"easy": 0, "medium": 1, "hard": 2},
        "medium": {"medium": 0, "easy": 1, "hard": 1},
        "hard": {"hard": 0, "medium": 1, "easy": 2},
    }[difficulty]

    by_topic: dict[str, list[QuestionRecord]] = {}
    for q in all_qs:
        by_topic.setdefault(q.topic, []).append(q)
    for items in by_topic.values():
        rng.shuffle(items)
        items.sort(key=lambda item: diff_rank.get(item.difficulty, 2))

    # Prioritize weakest topics first while still rotating across distinct topics
    weak_order = [t for t in (weak_topics or []) if t in by_topic]
    seen_weak = set(weak_order)
    other_topics = [t for t in by_topic.keys() if t not in seen_weak]
    rng.shuffle(other_topics)
    topics = weak_order + other_topics

    chosen: list[QuestionRecord] = []
    turn = 0
    while len(chosen) < target_n and any(by_topic.values()):
        topic = topics[turn % len(topics)]
        turn += 1
        if by_topic[topic]:
            chosen.append(by_topic[topic].pop(0))
    return chosen


DIFFICULTY_ORDER = ("easy", "medium", "hard")


def _next_adaptive_difficulty(current_difficulty: str, quality_score: float) -> str:
    idx = (
        DIFFICULTY_ORDER.index(current_difficulty) if current_difficulty in DIFFICULTY_ORDER else 1
    )
    if quality_score >= 82.0 and idx < len(DIFFICULTY_ORDER) - 1:
        return DIFFICULTY_ORDER[idx + 1]
    if quality_score < 48.0 and idx > 0:
        return DIFFICULTY_ORDER[idx - 1]
    return DIFFICULTY_ORDER[idx]


def _maybe_adapt_next_question(
    db: Session,
    sess: InterviewSession,
    plan: list[str],
    next_idx: int,
    current_difficulty: str,
    last_score: float,
) -> tuple[QuestionRecord | None, str, str | None]:
    """Swap the upcoming unasked question slot if score signals a difficulty step."""
    target_diff = _next_adaptive_difficulty(current_difficulty, last_score)
    default_rec = db.get(QuestionRecord, plan[next_idx]) if next_idx < len(plan) else None
    if default_rec is None or target_diff == current_difficulty:
        return default_rec, current_difficulty, None

    if default_rec.difficulty == target_diff:
        return (
            default_rec,
            target_diff,
            f"Adjusted difficulty toward {target_diff} based on recent performance.",
        )

    used_ids = set(plan[:next_idx])
    candidates = list(
        db.scalars(
            select(QuestionRecord).where(
                QuestionRecord.role_id == sess.role_id,
                QuestionRecord.difficulty == target_diff,
                QuestionRecord.question_id.not_in(used_ids),
            )
        ).all()
    )
    if not candidates:
        return default_rec, current_difficulty, None

    same_topic = [c for c in candidates if c.topic == default_rec.topic]
    chosen = same_topic[0] if same_topic else candidates[0]
    if chosen.question_id in plan[next_idx:]:
        swap_pos = plan.index(chosen.question_id, next_idx)
        plan[next_idx], plan[swap_pos] = plan[swap_pos], plan[next_idx]
    else:
        plan[next_idx] = chosen.question_id
    sess.plan_question_ids = list(plan)
    note = f"Difficulty adapted from {current_difficulty} to {target_diff}."
    return chosen, target_diff, note


def compute_voice_delivery(
    voice_metrics: VoiceMetricsInput | None,
    word_count: int,
) -> dict[str, Any] | None:
    """Compute objective speaking-pace and pause indicators (no psychological claims)."""
    if voice_metrics is None or voice_metrics.input_mode == "text":
        return None
    dur = voice_metrics.duration_seconds
    wpm: float | None = None
    if dur is not None and dur >= 3.0 and word_count > 0:
        wpm = round(word_count / (dur / 60.0), 1)
    return {
        "input_mode": voice_metrics.input_mode,
        "duration_seconds": round(dur, 1) if dur is not None else None,
        "speaking_pace_wpm": wpm,
        "pause_count": voice_metrics.pause_count,
        "longest_pause_seconds": round(voice_metrics.longest_pause_seconds, 1),
    }


def count_session_responses(db: Session, session_id: str) -> int:
    val = db.scalar(
        select(func.count(InterviewResponse.response_id)).where(
            InterviewResponse.session_id == session_id
        )
    )
    return int(val or 0)


def build_session_state(db: Session, sess: InterviewSession, role_name: str) -> SessionStateOut:
    answered = count_session_responses(db, sess.session_id)
    return SessionStateOut(
        session_id=sess.session_id,
        role=role_name,
        difficulty=sess.difficulty,
        duration_minutes=sess.duration_minutes,
        mode=sess.mode,
        focus_policy=sess.focus_policy,
        consent_save_transcript=sess.consent_save_transcript,
        session_status=sess.session_status,
        warning_count=sess.warning_count,
        max_warnings=MAX_FOCUS_WARNINGS,
        questions_planned=len(sess.plan_question_ids or []),
        questions_answered=answered,
        current_question_index=sess.current_question_index,
        current_question_id=sess.current_question_id,
        last_interviewer_prompt=sess.last_interviewer_prompt,
        start_time=_ensure_utc(sess.start_time) or datetime.now(UTC),
        end_time=_ensure_utc(sess.end_time),
    )


def _concept_texts_by_status(
    question: Question, signal: EvaluationSignal
) -> tuple[list[str], list[str]]:
    text_by_id = {c.id: c.text for c in question.expected_concepts}
    missed = [
        text_by_id.get(item.concept_id, item.concept_id)
        for item in signal.concept_coverage
        if item.status in {"missing", "partial"}
    ]
    contradicted = [
        text_by_id.get(item.concept_id, item.concept_id)
        for item in signal.concept_coverage
        if item.status == "contradicted"
    ]
    return missed, contradicted


def process_answer_turn(
    db: Session,
    sess: InterviewSession,
    role_name: str,
    answer_text: str,
    evaluator: EvaluatorProtocol,
    engine: AIInterviewEngine,
    voice_metrics: VoiceMetricsInput | None = None,
) -> SubmitAnswerResponse:
    """Evaluate one answer with the ML engine, store results, and ask next turn."""
    plan = list(sess.plan_question_ids or [])
    if not sess.current_question_id or sess.session_status != "in_progress":
        raise ValueError("Session is not currently accepting answers.")

    cur_rec = db.get(QuestionRecord, sess.current_question_id)
    if cur_rec is None:
        raise ValueError(f"Active question '{sess.current_question_id}' not found.")
    cur_q = record_to_question(cur_rec, role_name)

    # 1. ML Evaluation Engine (stateless, deterministic — NO LLM grading)
    signal = evaluator.evaluate(
        question=cur_q,
        candidate_answer=answer_text,
        follow_ups_asked=sess.follow_ups_asked,
    )

    # Adapt next unasked main question slot based on recent answer quality
    next_idx = sess.current_question_index + 1
    active_difficulty = cur_rec.difficulty
    adaptive_note: str | None = None
    if next_idx < len(plan):
        next_rec, active_difficulty, adaptive_note = _maybe_adapt_next_question(
            db=db,
            sess=sess,
            plan=plan,
            next_idx=next_idx,
            current_difficulty=cur_rec.difficulty,
            last_score=float(signal.quality_score.score),
        )
    else:
        next_rec = None
    next_q = record_to_question(next_rec, role_name) if next_rec is not None else None

    turn_index = count_session_responses(db, sess.session_id)
    turn_type = "follow_up" if sess.follow_ups_asked > 0 else "main"
    stored_transcript = answer_text.strip() if sess.consent_save_transcript else None

    eval_payload = signal.model_dump()
    voice_delivery = compute_voice_delivery(voice_metrics, signal.structure_indicators.word_count)
    if voice_delivery is not None:
        eval_payload["voice_delivery"] = voice_delivery

    rel_score = float(signal.relevance.probs.get("relevant", 0.0))
    db.add(
        InterviewResponse(
            session_id=sess.session_id,
            question_id=cur_q.question_id,
            parent_question_id=cur_q.question_id,
            turn_type=turn_type,
            turn_index=turn_index,
            interviewer_prompt=sess.last_interviewer_prompt or cur_q.question_text,
            transcript=stored_transcript,
            relevance_score=round(rel_score, 4),
            similarity_score=round(float(signal.semantic_similarity.reference_sim), 4),
            concept_coverage=round(float(signal.coverage_ratio), 4),
            quality_score=round(float(signal.quality_score.score), 2),
            evaluation_json=eval_payload,
            model_version=signal.model_version,
        )
    )
    db.flush()

    # 2. AI Interview Engine (read-only EvaluationSignal -> next conversational turn)
    state = InterviewState(
        role=role_name,
        difficulty=active_difficulty,
        mode=sess.mode,  # type: ignore[arg-type]
        follow_ups_asked=sess.follow_ups_asked,
        main_questions_asked=sess.current_question_index + 1,
    )
    turn = engine.decide_next_turn(
        state=state,
        current_question=cur_q,
        candidate_answer=answer_text,
        signal=signal,
        next_question=next_q,
    )

    completed = False
    if turn.intent in {"follow_up_clarify", "follow_up_deepen", "follow_up_scaffold"}:
        sess.follow_ups_asked = state.follow_ups_asked
        next_active_difficulty = cur_rec.difficulty
        adaptive_note = None
    elif turn.intent == "ask_main" and next_rec is not None:
        sess.current_question_index = next_idx
        sess.current_question_id = next_rec.question_id
        sess.follow_ups_asked = 0
        next_active_difficulty = next_rec.difficulty
    else:
        sess.current_question_id = None
        sess.follow_ups_asked = 0
        next_active_difficulty = cur_rec.difficulty
        completed = True

    sess.last_interviewer_prompt = turn.utterance
    if completed:
        finalize_session(db, sess, final_status="completed")
    else:
        db.commit()
        db.refresh(sess)

    # Anti-spoiler guardrail: ONLY attach live grading feedback/notes in practice mode!
    practice_feedback: PracticeFeedbackOut | None = None
    exposed_adaptive_note: str | None = None
    if sess.mode == "practice":
        missed, contradicted = _concept_texts_by_status(cur_q, signal)
        practice_feedback = PracticeFeedbackOut(
            relevance_label=signal.relevance.label,
            coverage_ratio=round(float(signal.coverage_ratio), 4),
            quality_score=round(float(signal.quality_score.score), 1),
            missing_concepts=missed,
            contradicted_concepts=contradicted,
        )
        exposed_adaptive_note = adaptive_note

    return SubmitAnswerResponse(
        session_id=sess.session_id,
        turn_index=turn_index,
        session_status=sess.session_status,
        interviewer_utterance=turn.utterance,
        interviewer_intent=turn.intent,
        questions_answered=turn_index + 1,
        questions_planned=len(plan),
        current_question_id=sess.current_question_id,
        active_difficulty=next_active_difficulty,
        practice_feedback=practice_feedback,
        adaptive_note=exposed_adaptive_note,
        session_completed=completed,
    )


def apply_focus_event(
    db: Session,
    sess: InterviewSession,
    event_type: str,
) -> FocusEventResponse:
    """Apply the transparent 5-warning policy server-side."""
    # Neutral audio/device alerts NEVER count as focus warnings.
    if event_type in {"mic_disconnected", "background_noise"}:
        msg = (
            "Microphone disconnected. Please reconnect your audio device to continue."
            if event_type == "mic_disconnected"
            else "Background noise detected. Please ensure your interview environment is quiet."
        )
        return FocusEventResponse(
            session_id=sess.session_id,
            event_type=event_type,
            counted_as_warning=False,
            warning_count=sess.warning_count,
            severity="neutral",
            policy_action="none",
            message=msg,
            session_status=sess.session_status,
        )

    counts = event_type in WARNING_EVENT_TYPES or (
        event_type == "fullscreen_exit" and sess.focus_policy == "five_warning_strict"
    )
    if not counts or sess.session_status != "in_progress":
        return FocusEventResponse(
            session_id=sess.session_id,
            event_type=event_type,
            counted_as_warning=False,
            warning_count=sess.warning_count,
            severity="neutral",
            policy_action="none",
            message="Focus event noted.",
            session_status=sess.session_status,
        )

    sess.warning_count += 1
    db.add(
        FocusEvent(
            session_id=sess.session_id,
            event_type=event_type,
            warning_number=sess.warning_count,
        )
    )

    if sess.warning_count == 1:
        severity, action = "info", "warn"
        message = (
            f"Focus interrupted (1/{MAX_FOCUS_WARNINGS}). "
            "Stay on this screen for a realistic mock interview."
        )
    elif sess.warning_count == 2:
        severity, action = "amber", "warn"
        message = (
            f"Focus interrupted (2/{MAX_FOCUS_WARNINGS}). Please keep focus on the interview tab."
        )
    elif sess.warning_count == 3:
        severity, action = "orange", "warn"
        message = (
            f"Focus interrupted (3/{MAX_FOCUS_WARNINGS}). "
            "Repeated interruptions may pause or end this mock session."
        )
    elif sess.warning_count == 4:
        severity, action = "red", "warn"
        message = (
            f"Final warning (4/{MAX_FOCUS_WARNINGS}). "
            "One more interruption will trigger the session focus policy."
        )
    else:
        severity = "limit_reached"
        if sess.mode == "practice" or sess.focus_policy == "warn_only":
            action = "warn_only"
            message = (
                f"Focus warning limit reached ({sess.warning_count}/{MAX_FOCUS_WARNINGS}). "
                "Practice mode remains open; consider resetting your focus."
            )
        elif sess.focus_policy == "five_warning_strict":
            action = "end_limit"
            message = (
                f"Fifth focus interruption ({sess.warning_count}/{MAX_FOCUS_WARNINGS}). "
                "Strict session ended; partial report is preserved."
            )
            finalize_session(db, sess, final_status="ended_focus_limit")
            return FocusEventResponse(
                session_id=sess.session_id,
                event_type=event_type,
                counted_as_warning=True,
                warning_count=sess.warning_count,
                severity=severity,
                policy_action=action,
                message=message,
                session_status=sess.session_status,
            )
        else:
            action = "pause_limit"
            message = (
                f"Fifth focus interruption ({sess.warning_count}/{MAX_FOCUS_WARNINGS}). "
                "Mock interview paused and finalized; partial report is preserved."
            )
            finalize_session(db, sess, final_status="ended_focus_limit")
            return FocusEventResponse(
                session_id=sess.session_id,
                event_type=event_type,
                counted_as_warning=True,
                warning_count=sess.warning_count,
                severity=severity,
                policy_action=action,
                message=message,
                session_status=sess.session_status,
            )

    db.commit()
    db.refresh(sess)
    return FocusEventResponse(
        session_id=sess.session_id,
        event_type=event_type,
        counted_as_warning=True,
        warning_count=sess.warning_count,
        severity=severity,  # type: ignore[arg-type]
        policy_action=action,  # type: ignore[arg-type]
        message=message,
        session_status=sess.session_status,
    )


def finalize_session(
    db: Session,
    sess: InterviewSession,
    final_status: str = "completed",
) -> None:
    """Finalize session score, update user TopicPerformance, and save recommendations."""
    if sess.session_status != "in_progress":
        return

    sess.session_status = final_status
    sess.end_time = datetime.now(UTC)

    responses = list(
        db.scalars(
            select(InterviewResponse).where(InterviewResponse.session_id == sess.session_id)
        ).all()
    )
    if responses:
        sess.overall_score = round(
            sum(r.quality_score for r in responses) / len(responses),
            2,
        )
        # Update TopicPerformance aggregates across session topics
        by_topic: dict[str, list[float]] = {}
        seen_qids = {r.question_id for r in responses}
        for r in responses:
            q_rec = db.get(QuestionRecord, r.question_id)
            if q_rec is not None:
                by_topic.setdefault(q_rec.topic, []).append(r.quality_score)

        for topic, scores in by_topic.items():
            existing = db.scalar(
                select(TopicPerformance).where(
                    TopicPerformance.user_id == sess.user_id,
                    TopicPerformance.topic == topic,
                )
            )
            if existing is None:
                db.add(
                    TopicPerformance(
                        user_id=sess.user_id,
                        topic=topic,
                        average_score=round(sum(scores) / len(scores), 2),
                        questions_attempted=len(scores),
                    )
                )
            else:
                prev_total = existing.average_score * existing.questions_attempted
                new_count = existing.questions_attempted + len(scores)
                existing.average_score = round((prev_total + sum(scores)) / new_count, 2)
                existing.questions_attempted = new_count

            # Generate rule-based weak-topic recommendation for scores below 75
            topic_avg = sum(scores) / len(scores)
            if topic_avg < 75.0:
                unseen_q = db.scalar(
                    select(QuestionRecord).where(
                        QuestionRecord.role_id == sess.role_id,
                        QuestionRecord.topic == topic,
                        QuestionRecord.question_id.not_in(seen_qids),
                    )
                )
                if unseen_q is not None:
                    db.add(
                        Recommendation(
                            user_id=sess.user_id,
                            recommended_topic=topic,
                            recommended_question=unseen_q.question_text,
                            recommendation_reason=(
                                f"Scored {topic_avg:.1f}/100 on {topic.replace('_', ' ')} "
                                "in your recent mock interview; practise this related prompt."
                            ),
                        )
                    )

    db.commit()
    db.refresh(sess)


def build_session_report(db: Session, sess: InterviewSession) -> SessionReportOut:
    """Assemble the complete Section 12 assessment dashboard report for a session."""
    role = db.get(Role, sess.role_id)
    role_name = role.role_name if role else "data_scientist"

    responses = list(
        db.scalars(
            select(InterviewResponse)
            .where(InterviewResponse.session_id == sess.session_id)
            .order_by(InterviewResponse.turn_index)
        ).all()
    )
    events = list(
        db.scalars(
            select(FocusEvent)
            .where(FocusEvent.session_id == sess.session_id)
            .order_by(FocusEvent.event_timestamp)
        ).all()
    )

    topic_scores: dict[str, list[float]] = {}
    all_missed: list[str] = []
    all_contradicted: list[str] = []
    turns: list[TurnReportOut] = []
    word_counts: list[int] = []
    rep_ratios: list[float] = []
    filler_rates: list[float] = []
    wpm_values: list[float] = []
    voice_durations: list[float] = []
    total_pauses = 0
    voice_turn_count = 0
    example_hits = 0

    for r in responses:
        q_rec = db.get(QuestionRecord, r.question_id)
        topic = q_rec.topic if q_rec else "unknown"
        concept_text_map = (
            {str(c["id"]): str(c["text"]) for c in q_rec.expected_concepts} if q_rec else {}
        )
        topic_scores.setdefault(topic, []).append(r.quality_score)

        eval_data: dict[str, Any] = r.evaluation_json or {}
        missed_t: list[str] = []
        contra_t: list[str] = []
        for item in eval_data.get("concept_coverage", []):
            cid = str(item.get("concept_id", ""))
            st = str(item.get("status", ""))
            txt = concept_text_map.get(cid, cid)
            if st in {"missing", "partial"}:
                missed_t.append(txt)
                if txt not in all_missed:
                    all_missed.append(txt)
            elif st == "contradicted":
                contra_t.append(txt)
                if txt not in all_contradicted:
                    all_contradicted.append(txt)

        struct = eval_data.get("structure_indicators", {})
        if struct:
            word_counts.append(int(struct.get("word_count", 0)))
            rep_ratios.append(float(struct.get("repetition_ratio", 0.0)))
            filler_rates.append(float(struct.get("filler_rate", 0.0)))
            if struct.get("has_example"):
                example_hits += 1

        vd = eval_data.get("voice_delivery")
        if isinstance(vd, dict):
            voice_turn_count += 1
            if vd.get("speaking_pace_wpm") is not None:
                wpm_values.append(float(vd["speaking_pace_wpm"]))
            if vd.get("duration_seconds") is not None:
                voice_durations.append(float(vd["duration_seconds"]))
            total_pauses += int(vd.get("pause_count", 0))

        turns.append(
            TurnReportOut(
                turn_index=r.turn_index,
                question_id=r.question_id,
                topic=topic,
                turn_type=r.turn_type,
                interviewer_prompt=r.interviewer_prompt,
                transcript=r.transcript,
                relevance_score=r.relevance_score,
                similarity_score=r.similarity_score,
                concept_coverage=r.concept_coverage,
                quality_score=r.quality_score,
                model_version=r.model_version,
                missed_concepts=missed_t,
                contradicted_concepts=contra_t,
            )
        )

    n = len(responses)
    topic_breakdown = [
        {
            "topic": t,
            "average_score": round(sum(vals) / len(vals), 1),
            "questions_attempted": len(vals),
        }
        for t, vals in sorted(topic_scores.items())
    ]

    overall = sess.overall_score
    if overall is None:
        next_diff = sess.difficulty
    elif overall >= 80 and sess.difficulty == "easy":
        next_diff = "medium"
    elif overall >= 80 and sess.difficulty == "medium":
        next_diff = "hard"
    elif overall < 55 and sess.difficulty == "hard":
        next_diff = "medium"
    elif overall < 55 and sess.difficulty == "medium":
        next_diff = "easy"
    else:
        next_diff = sess.difficulty

    user_recs = list(
        db.scalars(
            select(Recommendation)
            .where(Recommendation.user_id == sess.user_id)
            .order_by(Recommendation.created_at.desc())
            .limit(6)
        ).all()
    )

    start_utc = _ensure_utc(sess.start_time)
    end_utc = _ensure_utc(sess.end_time)
    duration_sec = int((end_utc - start_utc).total_seconds()) if (start_utc and end_utc) else None

    return SessionReportOut(
        session_id=sess.session_id,
        role=role_name,
        difficulty=sess.difficulty,
        mode=sess.mode,
        session_status=sess.session_status,
        start_time=start_utc or datetime.now(UTC),
        end_time=end_utc,
        duration_seconds=duration_sec,
        overall_score=overall,
        questions_planned=len(sess.plan_question_ids or []),
        questions_attempted=n,
        technical_assessment={
            "avg_relevance": round(sum(r.relevance_score for r in responses) / n, 3) if n else 0.0,
            "avg_similarity": (
                round(sum(r.similarity_score for r in responses) / n, 3) if n else 0.0
            ),
            "avg_concept_coverage": (
                round(sum(r.concept_coverage for r in responses) / n, 3) if n else 0.0
            ),
            "topic_breakdown": topic_breakdown,
            "missed_concepts": all_missed,
            "contradicted_concepts": all_contradicted,
            "recommended_next_difficulty": next_diff,
        },
        communication_indicators={
            "avg_word_count": round(sum(word_counts) / len(word_counts), 1) if word_counts else 0.0,
            "example_rate": round(example_hits / n, 3) if n else 0.0,
            "avg_repetition_ratio": (
                round(sum(rep_ratios) / len(rep_ratios), 3) if rep_ratios else 0.0
            ),
            "avg_filler_rate": (
                round(sum(filler_rates) / len(filler_rates), 3) if filler_rates else 0.0
            ),
            "voice_turn_count": voice_turn_count,
            "avg_speaking_pace_wpm": (
                round(sum(wpm_values) / len(wpm_values), 1) if wpm_values else None
            ),
            "avg_response_duration_sec": (
                round(sum(voice_durations) / len(voice_durations), 1) if voice_durations else None
            ),
            "total_pauses": total_pauses,
            "disclaimer": (
                "Objective text-structure and audio-timing indicators only; not a measure of "
                "confidence or personality."
            ),
        },
        focus_report={
            "warning_count": sess.warning_count,
            "max_warnings": MAX_FOCUS_WARNINGS,
            "session_status": sess.session_status,
            "events": [
                FocusEventOut(
                    event_type=e.event_type,
                    warning_number=e.warning_number,
                    event_timestamp=_ensure_utc(e.event_timestamp) or datetime.now(UTC),
                ).model_dump(mode="json")
                for e in events
            ],
            "disclaimer": (
                "Detected focus interruptions reflect browser visibility/focus events only and "
                "do not prove misconduct."
            ),
        },
        recommendations=[
            RecommendationOut(
                recommendation_id=rec.recommendation_id,
                recommended_topic=rec.recommended_topic,
                recommended_question=rec.recommended_question,
                recommendation_reason=rec.recommendation_reason,
            )
            for rec in user_recs
        ],
        turns=turns,
    )
