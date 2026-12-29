"""Verify Alembic initial migration upgrades, downgrades, and re-upgrades cleanly."""

from __future__ import annotations

from pathlib import Path

from alembic.config import Config
from sqlalchemy import create_engine, inspect

from alembic import command

ROOT = Path(__file__).resolve().parents[1]


def test_alembic_upgrade_downgrade_roundtrip(tmp_path: Path) -> None:
    db_path = tmp_path / "alembic_test.db"
    url = f"sqlite:///{db_path}"

    cfg = Config(str(ROOT / "alembic.ini"))
    cfg.set_main_option("script_location", str(ROOT / "alembic"))
    cfg.set_main_option("sqlalchemy.url", url)

    command.upgrade(cfg, "head")
    engine = create_engine(url)
    tables = set(inspect(engine).get_table_names())
    expected = {
        "users",
        "roles",
        "questions",
        "interview_sessions",
        "interview_responses",
        "focus_events",
        "topic_performance",
        "recommendations",
    }
    assert expected.issubset(tables)
    engine.dispose()

    command.downgrade(cfg, "base")
    engine = create_engine(url)
    remaining = set(inspect(engine).get_table_names()) - {"alembic_version"}
    assert remaining == set()
    engine.dispose()

    command.upgrade(cfg, "head")
