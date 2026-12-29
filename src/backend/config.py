"""Environment-driven backend configuration."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Settings:
    database_url: str
    jwt_secret_key: str
    jwt_algorithm: str
    access_token_expire_minutes: int
    cors_origins: list[str]
    llm_api_base_url: str
    llm_api_key: str
    llm_model: str
    questions_seed_path: Path
    extra_question_seed_paths: tuple[Path, ...] = ()


def get_settings() -> Settings:
    raw_origins = os.getenv("CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173")
    default_db = f"sqlite:///{ROOT_DIR / 'data' / 'prepmate_dev.db'}"
    processed = ROOT_DIR / "data" / "processed"
    return Settings(
        database_url=os.getenv("DATABASE_URL", default_db),
        jwt_secret_key=os.getenv("JWT_SECRET_KEY", "change-me-in-production-dev-only"),
        jwt_algorithm="HS256",
        access_token_expire_minutes=int(os.getenv("ACCESS_TOKEN_EXPIRE_MINUTES", "60")),
        cors_origins=[o.strip() for o in raw_origins.split(",") if o.strip()],
        llm_api_base_url=os.getenv("LLM_API_BASE_URL", "").strip(),
        llm_api_key=os.getenv("LLM_API_KEY", "").strip(),
        llm_model=os.getenv("LLM_MODEL", "").strip(),
        questions_seed_path=processed / "questions_ds_v2.jsonl",
        extra_question_seed_paths=(
            processed / "questions_sde_v1.jsonl",
            processed / "questions_ai_v1.jsonl",
            processed / "questions_mle_v1.jsonl",
        ),
    )
