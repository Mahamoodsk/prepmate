# PrepMate Backend + ML Evaluation Engine (CPU-only)
# Plan for 2-4 GB container RAM (~1.11 GB peak RSS measured for MiniLM + nli-roberta-base).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/src \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# Create non-root runtime user
RUN useradd --create-home --shell /usr/sbin/nologin appuser

# Install CPU-only PyTorch first to avoid ~2.5 GB of unused CUDA wheels
COPY requirements-stage1.txt requirements-stage2.txt ./
RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu "torch>=2.4" \
    && pip install --no-cache-dir -r requirements-stage1.txt -r requirements-stage2.txt \
    && python -m spacy download en_core_web_sm

# Copy application code, migrations, and validated question bank
COPY pyproject.toml alembic.ini ./
COPY alembic ./alembic
COPY src ./src
COPY scripts ./scripts
COPY data/processed ./data/processed
COPY artifacts ./artifacts

# Ensure writable cache & artifact directories for non-root user
RUN mkdir -p /app/.cache/huggingface /app/data \
    && chown -R appuser:appuser /app

USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import os, urllib.request; port = os.environ.get('PORT', '8000'); urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=4)"

# Apply Alembic migrations (PostgreSQL or SQLite), then start FastAPI
CMD ["sh", "-c", "alembic upgrade head && uvicorn backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
