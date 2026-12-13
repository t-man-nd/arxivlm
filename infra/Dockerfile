# syntax=docker/dockerfile:1
FROM python:3.12-slim AS builder

COPY --from=ghcr.io/astral-sh/uv:0.5 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src ./src
COPY migrations ./migrations
COPY alembic.ini ./
RUN uv sync --frozen --no-dev

FROM python:3.12-slim AS runtime

RUN groupadd --gid 10001 arxivlm \
    && useradd --uid 10001 --gid arxivlm --create-home --shell /usr/sbin/nologin arxivlm

WORKDIR /app

COPY --from=builder --chown=arxivlm:arxivlm /app/.venv /app/.venv
COPY --from=builder --chown=arxivlm:arxivlm /app/src /app/src
COPY --from=builder --chown=arxivlm:arxivlm /app/migrations /app/migrations
COPY --from=builder --chown=arxivlm:arxivlm /app/alembic.ini /app/alembic.ini

RUN mkdir -p /app/data/models /app/data/exports \
    && chown -R arxivlm:arxivlm /app/data

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

USER arxivlm

EXPOSE 8000

CMD ["/app/.venv/bin/uvicorn", "arxivlm.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
