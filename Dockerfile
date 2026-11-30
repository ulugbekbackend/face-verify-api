# syntax=docker/dockerfile:1

FROM python:3.12-slim AS models
RUN apt-get update \
    && apt-get install -y --no-install-recommends curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /build
COPY scripts/download_models.sh scripts/download_models.sh
RUN sh scripts/download_models.sh /build/models

FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /srv

COPY requirements.txt .
RUN pip install -r requirements.txt

RUN useradd --system --create-home --uid 10001 appuser \
    && mkdir -p /srv/data && chown appuser /srv/data

COPY --from=models /build/models /srv/models
COPY alembic.ini .
COPY migrations migrations
COPY face_core face_core
COPY app app
COPY scripts scripts

USER appuser

HEALTHCHECK --interval=30s --timeout=5s --start-period=40s --retries=3 \
    CMD python -c "import sys, urllib.request; urllib.request.urlopen(sys.argv[1], timeout=4)" \
    "http://127.0.0.1:${API_PORT}/health/live"

CMD ["sh", "-c", "exec uvicorn app.main:create_app --factory --host 0.0.0.0 --port ${API_PORT} --no-access-log"]
