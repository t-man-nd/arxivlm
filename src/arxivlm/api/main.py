"""FastAPI application factory, domain exception handlers, and lifespan management (M5/M6)."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

from arxivlm.api.deps import AppContainer
from arxivlm.api.routers import ask, search, system, watches
from arxivlm.core.config import Settings, get_settings
from arxivlm.core.errors import (
    BudgetExceededError,
    NotFoundError,
    RateLimitError,
    SourceError,
)
from arxivlm.core.logging import configure_logging, get_logger
from arxivlm.llm.client import LLMClient
from arxivlm.pipeline.crawler import SessionFactory
from arxivlm.pipeline.embed import Embedder
from arxivlm.search.rerank import Reranker
from arxivlm.sources.base import SourceAdapter
from arxivlm.worker.tasks import BackgroundTaskRunner

logger = get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    *,
    session_factory: SessionFactory | None = None,
    adapters: Sequence[SourceAdapter] | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    llm_client: LLMClient | None = None,
    task_runner: BackgroundTaskRunner | None = None,
) -> FastAPI:
    """Create and configure the single-user local-only arxivLM FastAPI application."""
    cfg = settings if settings is not None else get_settings()

    container = AppContainer(
        settings=cfg,
        session_factory=session_factory,
        adapters=adapters,
        embedder=embedder,
        reranker=reranker,
        llm_client=llm_client,
        task_runner=task_runner,
    )

    @asynccontextmanager
    async def _lifespan(application: FastAPI) -> AsyncIterator[None]:
        _ = application
        configure_logging(cfg.log_level, json_logs=cfg.json_logs)
        logger.info("api_startup", host=cfg.host, port=cfg.port)
        try:
            yield
        finally:
            await container.aclose()
            logger.info("api_shutdown")

    application = FastAPI(
        title="arxivLM",
        version="0.1.0",
        description="Query-driven scientific-paper search engine, versioned datasets, SQL stats, and grounded RAG.",
        lifespan=_lifespan,
    )
    application.state.container = container

    @application.exception_handler(NotFoundError)
    async def _handle_not_found(request: Request, exc: NotFoundError) -> JSONResponse:
        _ = request
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"detail": str(exc)},
        )

    @application.exception_handler(BudgetExceededError)
    async def _handle_budget_exceeded(request: Request, exc: BudgetExceededError) -> JSONResponse:
        _ = request
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"detail": str(exc), "error": "budget_exceeded"},
        )

    @application.exception_handler(RateLimitError)
    async def _handle_rate_limit(request: Request, exc: RateLimitError) -> JSONResponse:
        _ = request
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"detail": str(exc), "source": exc.source},
        )

    @application.exception_handler(SourceError)
    async def _handle_source_error(request: Request, exc: SourceError) -> JSONResponse:
        _ = request
        return JSONResponse(
            status_code=status.HTTP_502_BAD_GATEWAY,
            content={"detail": str(exc), "source": exc.source},
        )

    application.include_router(system.router)
    application.include_router(search.router)
    application.include_router(watches.router)
    application.include_router(ask.router)

    return application


app = create_app()
