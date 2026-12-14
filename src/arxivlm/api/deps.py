"""Dependency container and FastAPI request dependencies for arxivLM."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import Annotated, cast

from fastapi import Depends, Request
from fastapi.templating import Jinja2Templates
from sqlalchemy.ext.asyncio import AsyncSession

from arxivlm.core.config import Settings, get_settings
from arxivlm.db.session import get_session_factory
from arxivlm.llm.client import LLMClient
from arxivlm.pipeline.crawler import SessionFactory
from arxivlm.pipeline.embed import Embedder, FastEmbedder
from arxivlm.search.rerank import Reranker, build_reranker
from arxivlm.sources import build_default_adapters
from arxivlm.sources.base import SourceAdapter
from arxivlm.sources.http import ScholarlyHttpClient
from arxivlm.worker.tasks import BackgroundTaskRunner

_TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"


class AppContainer:
    """Holds lazy or injected application singletons bound to ``app.state.container``."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        session_factory: SessionFactory | None = None,
        adapters: Sequence[SourceAdapter] | None = None,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        llm_client: LLMClient | None = None,
        task_runner: BackgroundTaskRunner | None = None,
    ) -> None:
        self.settings: Settings = settings if settings is not None else get_settings()
        self._session_factory: SessionFactory | None = session_factory
        self._adapters: list[SourceAdapter] | None = list(adapters) if adapters is not None else None
        self._owned_http_client: ScholarlyHttpClient | None = None
        self._embedder: Embedder | None = embedder
        self._reranker: Reranker | None = reranker
        self._llm_client: LLMClient | None = llm_client
        self.task_runner: BackgroundTaskRunner = task_runner if task_runner is not None else BackgroundTaskRunner()
        self.templates: Jinja2Templates = Jinja2Templates(directory=str(_TEMPLATES_DIR))

    def get_session_factory(self) -> SessionFactory:
        """Return injected session factory or current global ``async_sessionmaker``."""
        if self._session_factory is not None:
            return self._session_factory
        return get_session_factory()

    def get_adapters(self) -> list[SourceAdapter]:
        """Return injected source adapters or lazily instantiate all 5 official scholarly adapters."""
        if self._adapters is None:
            self._owned_http_client = ScholarlyHttpClient(settings=self.settings)
            self._adapters = build_default_adapters(self._owned_http_client, settings=self.settings)
        return self._adapters

    def get_embedder(self) -> Embedder:
        """Return injected embedder or lazily instantiate the ONNX ``FastEmbedder``."""
        if self._embedder is None:
            self._embedder = FastEmbedder(
                model_name=self.settings.embedding_model,
                cache_dir=self.settings.model_cache_dir,
                batch_size=self.settings.embedding_batch_size,
            )
        return self._embedder

    def get_reranker(self) -> Reranker:
        """Return injected reranker or build configured reranker."""
        if self._reranker is None:
            self._reranker = build_reranker(self.settings)
        return self._reranker

    def get_llm_client(self) -> LLMClient:
        """Return injected LiteLLM client or lazily instantiate ``LLMClient``."""
        if self._llm_client is None:
            self._llm_client = LLMClient(settings=self.settings)
        return self._llm_client

    async def aclose(self) -> None:
        """Cancel running crawl tasks and close any owned HTTP client."""
        await self.task_runner.shutdown()
        if self._owned_http_client is not None:
            await self._owned_http_client.aclose()
            self._owned_http_client = None


def get_container(request: Request) -> AppContainer:
    """Retrieve ``AppContainer`` attached to the FastAPI application instance."""
    return cast(AppContainer, request.app.state.container)


def get_app_settings(request: Request) -> Settings:
    """FastAPI dependency returning active ``Settings``."""
    return get_container(request).settings


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    """FastAPI dependency yielding an ``AsyncSession`` from the active session factory."""
    factory = get_container(request).get_session_factory()
    async with factory() as session:
        yield session


ContainerDep = Annotated[AppContainer, Depends(get_container)]
SessionDep = Annotated[AsyncSession, Depends(get_session)]
