# ---- Personal Chief of Staff API (non-root) ----
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    DATA_DIR=/app/data

WORKDIR /app

# 1) Dependencies first -> this layer is cached until requirements.txt changes.
COPY requirements.txt .
RUN pip install -r requirements.txt

# 2) Unprivileged user (no login shell, no home-dir secrets).
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

# 3) App code. data/ must be writable by the app user; code stays read-only to it.
COPY app/ ./app/
COPY --chown=app:app tests/ ./tests/
COPY pytest.ini .
COPY --chown=app:app data/ ./data/

USER app
EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status==200 else 1)"

# OPENAI_API_KEY / LANGSMITH_* are injected at runtime (-e or --env-file), never baked in.
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
