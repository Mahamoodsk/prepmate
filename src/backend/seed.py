"""Idempotent database seeder for PrepMate roles and validated question bank JSONL."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.models import QuestionRecord, Role
from ml_eval.schemas import Question

DEFAULT_ROLES: tuple[tuple[str, str], ...] = (
    ("data_scientist", "Data Scientist"),
    ("sde", "Software Development Engineer (SDE)"),
    ("ai_engineer", "AI Engineer"),
    ("ml_engineer", "Machine Learning Engineer"),
)


def seed_roles_and_questions(
    db: Session, questions_jsonl: Path | Sequence[Path]
) -> dict[str, int]:
    """Insert missing roles and upsert validated questions idempotently."""
    role_map: dict[str, Role] = {}
    roles_added = 0
    for role_name, display_name in DEFAULT_ROLES:
        existing = db.scalar(select(Role).where(Role.role_name == role_name))
        if existing is None:
            existing = Role(role_name=role_name, display_name=display_name)
            db.add(existing)
            db.flush()
            roles_added += 1
        role_map[role_name] = existing

    paths = [questions_jsonl] if isinstance(questions_jsonl, Path) else list(questions_jsonl)
    questions_added = 0
    questions_updated = 0
    for q_path in paths:
        if not q_path.exists():
            continue
        for raw_line in q_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            q = Question.model_validate_json(line)
            role = role_map[q.role]
            existing_q = db.get(QuestionRecord, q.question_id)
            concepts_payload = [c.model_dump() for c in q.expected_concepts]
            if existing_q is None:
                db.add(
                    QuestionRecord(
                        question_id=q.question_id,
                        role_id=role.role_id,
                        topic=q.topic,
                        difficulty=q.difficulty,
                        question_text=q.question_text,
                        reference_answer=q.reference_answer,
                        expected_concepts=concepts_payload,
                        source=q.source,
                        source_url=q.source_url,
                    )
                )
                questions_added += 1
            else:
                existing_q.role_id = role.role_id
                existing_q.topic = q.topic
                existing_q.difficulty = q.difficulty
                existing_q.question_text = q.question_text
                existing_q.reference_answer = q.reference_answer
                existing_q.expected_concepts = concepts_payload
                existing_q.source = q.source
                existing_q.source_url = q.source_url
                questions_updated += 1

    db.commit()
    return {
        "roles_added": roles_added,
        "questions_added": questions_added,
        "questions_updated": questions_updated,
    }
