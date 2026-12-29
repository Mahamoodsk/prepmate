# PrepMate

**Live ML-Powered Technical Interview Simulation and Personalised Assessment Platform**

PrepMate simulates realistic one-on-one technical mock interviews while keeping the **conversational AI interviewer** and the **ML answer evaluation engine** strictly decoupled:

1. **ML Evaluation Engine (`src/ml_eval/`)** — Stateless, deterministic ML/NLP pipeline that evaluates candidate answers for relevance, semantic similarity, concept coverage/contradiction, structure indicators, and an explainable 0–100 quality score. No LLM computes grades.
2. **AI Interview Engine *(Stage 2)*** — Conversational interviewer that follows a structured interview plan, consumes read-only ML evaluation signals, asks relevant follow-ups, and avoids leaking answers during mock interviews.
3. **Personalisation & Voice *(Stage 3)*** — Transient speech-to-text, spoken interviewer responses, adaptive difficulty, and targeted weak-topic recommendations.

> **Current Status:** **Stages 1, 2 & 3 complete (`ml_eval-v1.1-starter`, API `v0.3.0`)** — end-to-end decoupled ML evaluation, FastAPI REST/WS backend, React live interview room with debounced 5-warning Focus Mode, adaptive difficulty, weak-topic planning, TTS, and transient voice STT architecture.  
> **Honesty notice:** ML metrics are currently benchmarked on our **256-row starter seed dataset** (`synthetic` / `noisy_stt`, `seed_draft`). Next critical step before citing production accuracy: collect real human answers & run the 60-row blind peer check. See [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

---

## Development Roadmap

- [x] **Phase 1.0** — Repository skeleton, architecture blueprint, Pydantic data/evaluation contracts
- [x] **Phase 1.1** — Data Scientist question bank (`v1`: 32 original; `v2`: 56 across 11 topics with CC BY 4.0 attribution) & rubric (`v1.0`)
- [x] **Phase 1.2** — Starter dataset (256 rows, 8 archetypes), blind 60-row peer CSV & agreement tools, frozen topic-balanced `question_id` split
- [x] **Phase 1.3** — Dual-track NLP preprocessing (`spaCy` `en_core_web_sm`, negation preservation, tech tokens, safe STT cleanup, filler/IDK cues)
- [x] **Phase 1.4** — Honest baseline pipeline (TF-IDF, keyword coverage, formula/Ridge score)
- [x] **Phase 1.5** — Bi-encoder similarity (`all-MiniLM-L6-v2`) + NLI concept coverage/contradiction (`nli-roberta-base`, atomic top-1 clause fix)
- [x] **Phase 1.6** — Relevance classifier (`LogisticRegression` via `GroupKFold` CV) & deterministic structure indicators
- [x] **Phase 1.7** — Quality score regression (`RandomForest`), OOF stacking, ablations, learning curve, STT-noise robustness, explainability
- [x] **Phase 1.8** — Untouched test evaluation, error analysis, packaged `PrepMateEvaluator`, [docs/MODEL_CARD.md](docs/MODEL_CARD.md)
- [ ] **Data Gate** — Collect real human answers across DS/SDE/AI/ML (`data/annotation/`), run 60-row blind peer agreement (`compute_agreement.py`), and re-train (see [docs/STUDENT_PILOT_AND_DATA_GATE.md](docs/STUDENT_PILOT_AND_DATA_GATE.md))
- [x] **Phase 2.1** — FastAPI auth/catalog/privacy API, PostgreSQL-ready SQLAlchemy schema + seeder, decoupled AI Interview Engine
- [x] **Phase 2.2** — Live interview session REST + WebSocket APIs, ML evaluator hookup, 5-warning focus events, assessment reports & recommendations
- [x] **Phase 2.3** — React + TypeScript live interview room, debounced 5-warning Focus Mode & assessment dashboard
- [x] **Stage 3** — Weak-topic history planning, mid-session adaptive difficulty, spoken TTS, transient voice STT endpoint (`faster-whisper` RAM-only / disclosed browser fallback), speaking-pace & pause indicators
- [x] **Deployment & Migrations** — Alembic schema migrations (`alembic/`), CPU-only `Dockerfile`, `docker-compose.yml` (PostgreSQL 16 + optional full backend profile), `frontend/vercel.json`, and [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md)
- [x] **Multi-Role Question Banks (146 Questions)** — Added validated original question banks for **SDE** (`27`, 9 topics), **AI Engineer** (`33`, 11 topics), and **ML Engineer** (`30`, 10 topics) alongside **Data Scientist** (`56`, 11 topics). See [docs/DATA_SOURCES.md](docs/DATA_SOURCES.md).
- [x] **Data Gate & Student Pilot Kit** — Candidate-safe collection CSVs for all 4 roles, `scripts/human_annotation_kit.py` converter/validator, pilot feedback template, and [docs/STUDENT_PILOT_AND_DATA_GATE.md](docs/STUDENT_PILOT_AND_DATA_GATE.md)

---

## Design Principles

* **Data Scientist first for Stage 1 ML training, all 4 roles live in the app** — Stage 1 ML calibration prioritized deep DS evaluation first; `data_scientist`, `sde`, `ai_engineer`, and `ml_engineer` all run live end-to-end (`146` total questions).
* **8 GB RAM friendly** — compact pretrained models (`all-MiniLM-L6-v2` + compact NLI cross-encoder) and small, interpretable tabular regressors.
* **No data leakage** — train/val/test splits are grouped strictly by `question_id`.
* **Privacy by design** — no raw audio/video storage, no hidden monitoring, and honest disclosure of browser Focus Mode limits.

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full architecture details, engine contracts, the five-warning Focus Mode policy, and privacy boundaries.

---

## Project Structure

```text
prepmate/
├── alembic/            # Alembic database migration environment & revisions (0001_initial_schema)
├── alembic.ini         # Alembic configuration
├── data/
│   ├── raw/            # Draft/raw question and answer sources (private files gitignored)
│   ├── processed/      # Schema-validated JSONL datasets & frozen group splits
│   └── annotation/     # Blind peer double-labeling sheets (60-row agreement check)
├── docs/               # ARCHITECTURE.md, RUBRIC_V1.md, DATA_SOURCES.md, MODEL_CARD.md, DEPLOYMENT.md
├── experiments/        # Logged baseline & ablation metrics (JSON)
├── artifacts/          # Saved model binaries (gitignored; reproducible via scripts/train_stage1.py)
├── frontend/           # React + TypeScript + Vite SPA, Focus Mode, voice hooks & vercel.json
├── scripts/            # CLI utilities for validation, splitting, feature extraction, and training
├── src/
│   ├── ml_eval/        # Decoupled ML Evaluation Engine (preprocess, semantic, nli, scoring, evaluator)
│   ├── interview_engine/ # Decoupled AI Interview Engine (structured plan, anti-spoiler guardrails)
│   └── backend/        # FastAPI app, SQLAlchemy models, auth, WS sessions, RAM-only voice STT
├── tests/              # Pytest suite covering ML engine, API/WS, voice, and Alembic migrations
├── Dockerfile          # CPU-only backend container (2-4 GB RAM recommended)
└── docker-compose.yml  # Local PostgreSQL 16 + optional full-stack backend profile
```

## Quickstart

See [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for full local, Docker Compose (PostgreSQL 16), Alembic migration, and Vercel/container production hosting instructions.

```bash
# Backend + ML Engine (zero-setup SQLite)
python3 -m venv .venv
source .venv/bin/activate
pip install --extra-index-url https://download.pytorch.org/whl/cpu "torch>=2.4"
pip install -r requirements-stage1.txt -r requirements-stage2.txt
python -m spacy download en_core_web_sm
PYTHONPATH=src alembic upgrade head
pytest -q
ruff check .

# Frontend (separate terminal)
cd frontend && npm install && npm run build
```
