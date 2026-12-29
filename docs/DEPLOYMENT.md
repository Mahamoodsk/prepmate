# PrepMate Deployment & Migrations Guide

## 1. Local Development (Zero-Setup SQLite)

```bash
# Backend + ML Engine
python3 -m venv .venv
source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu "torch>=2.4"
pip install -r requirements-stage1.txt -r requirements-stage2.txt
python -m spacy download en_core_web_sm

# Optional: rebuild Stage 1 ML artifacts if artifacts/v1/ is absent
PYTHONPATH=src python scripts/extract_features.py
PYTHONPATH=src python scripts/train_stage1.py

# Apply migrations and start API
PYTHONPATH=src .venv/bin/alembic upgrade head
PYTHONPATH=src .venv/bin/uvicorn backend.main:app --host 127.0.0.1 --port 8000

# Frontend (separate terminal)
cd frontend && npm install && npm run dev
```

---

## 2. Local PostgreSQL 16 (Docker Compose)

```bash
# Database only (fast dev)
docker compose up -d postgres

# Set DATABASE_URL in .env:
# DATABASE_URL=postgresql+psycopg://prepmate:prepmate_dev_change_me@localhost:5432/prepmate
PYTHONPATH=src .venv/bin/alembic upgrade head

# Or run Postgres + containerized FastAPI backend together:
docker compose --profile full up --build
```

---

## 3. Production Hosting Checklist

### Backend Container (Railway / Fly.io / Render / VPS)
* **RAM Requirement:** Provision **2–4 GB RAM**. Measured peak RSS for `all-MiniLM-L6-v2` + `cross-encoder/nli-roberta-base` is **`~1.11 GB`** — 512 MB free-tier containers will OOM.
* **Required Environment Variables:**
  * `DATABASE_URL`: Managed PostgreSQL connection URL (`postgresql+psycopg://...`).
  * `JWT_SECRET_KEY`: Generate securely (`python -c "import secrets; print(secrets.token_urlsafe(48))"`).
  * `CORS_ORIGINS`: Exact deployed Vercel frontend URL(s), comma-separated.
* **Optional Environment Variables:**
  * `LLM_API_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL` (any OpenAI-compatible provider for natural LLM phrasing; falls back deterministically when unset).
  * Install `faster-whisper` only if you want server-side local RAM-only Whisper STT (`POST /voice/transcribe`).
* **ML Artifacts:** `artifacts/` is gitignored. Before starting production traffic, either bake trained `artifacts/v1/` into your build context, mount a persistent volume containing `artifacts/v1/`, or run `scripts/extract_features.py && scripts/train_stage1.py` once.

### Frontend (Vercel)
1. Import the GitHub repository in Vercel.
2. Set **Root Directory** to `frontend`.
3. Set Environment Variable `VITE_API_URL` to your deployed FastAPI URL (no trailing slash).
4. [frontend/vercel.json](../frontend/vercel.json) already configures SPA rewrites and security/permissions headers (`camera=(self)`, `microphone=(self)`, `geolocation=()`).

---

## 4. Database Migrations Workflow (Alembic)

```bash
# Check current revision
PYTHONPATH=src .venv/bin/alembic current

# Apply latest migrations
PYTHONPATH=src .venv/bin/alembic upgrade head

# Generate a new migration after editing src/backend/models.py
PYTHONPATH=src .venv/bin/alembic revision --autogenerate -m "describe change"
```

> **Note:** On a brand-new database, running `alembic upgrade head` creates all 8 tables; FastAPI's startup lifespan idempotently seeds all 4 roles and **146 questions** (`questions_ds_v2.jsonl`, `questions_sde_v1.jsonl`, `questions_ai_v1.jsonl`, `questions_mle_v1.jsonl`).
