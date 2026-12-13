"""Async background crawl queue, pending CrawlJob processor, and scheduled S2 watch runner."""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from sqlalchemy import or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from arxivlm.core.config import Settings, get_settings
from arxivlm.core.logging import get_logger
from arxivlm.db.models import CrawlJob, DatasetVersion, Query, QueryWatch, WatchRun
from arxivlm.db.session import get_session_factory
from arxivlm.pipeline.crawler import CrawlSummary, SessionFactory, execute_search_pipeline
from arxivlm.pipeline.embed import Embedder, FastEmbedder
from arxivlm.pipeline.watch import record_watch_delta
from arxivlm.search.rerank import Reranker
from arxivlm.sources import build_default_adapters
from arxivlm.sources.base import SourceAdapter
from arxivlm.sources.http import ScholarlyHttpClient

logger = get_logger(__name__)


class BackgroundTaskRunner:
    """In-process asyncio crawl task coordinator with SSE progress pub-sub queues."""

    def __init__(self) -> None:
        self._tasks: dict[UUID, asyncio.Task[CrawlSummary]] = {}
        self._latest_events: dict[UUID, dict[str, Any]] = {}
        self._subscribers: dict[UUID, set[asyncio.Queue[dict[str, Any]]]] = {}

    def subscribe(self, query_id: UUID) -> asyncio.Queue[dict[str, Any]]:
        """Subscribe to real-time progress dictionaries emitted for ``query_id``."""
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        self._subscribers.setdefault(query_id, set()).add(queue)
        if query_id in self._latest_events:
            queue.put_nowait(dict(self._latest_events[query_id]))
        return queue

    def unsubscribe(self, query_id: UUID, queue: asyncio.Queue[dict[str, Any]]) -> None:
        """Remove an SSE subscriber queue for ``query_id``."""
        subs = self._subscribers.get(query_id)
        if subs is not None:
            subs.discard(queue)
            if not subs:
                self._subscribers.pop(query_id, None)

    def get_latest_event(self, query_id: UUID) -> dict[str, Any] | None:
        """Return the latest recorded progress snapshot for ``query_id``, if any."""
        ev = self._latest_events.get(query_id)
        return dict(ev) if ev is not None else None

    def is_running(self, query_id: UUID) -> bool:
        """Return True if an active crawl task is currently executing for ``query_id``."""
        task = self._tasks.get(query_id)
        return task is not None and not task.done()

    def _publish(self, query_id: UUID, event: dict[str, Any]) -> None:
        self._latest_events[query_id] = dict(event)
        for queue in list(self._subscribers.get(query_id, ())):
            queue.put_nowait(dict(event))

    def enqueue_crawl(
        self,
        *,
        session_factory: SessionFactory,
        query_id: UUID,
        adapters: Sequence[SourceAdapter],
        embedder: Embedder,
        reranker: Reranker | None = None,
        force_refresh: bool = False,
        settings: Settings | None = None,
        progress_cb: Callable[[dict[str, Any]], Any] | None = None,
    ) -> asyncio.Task[CrawlSummary]:
        """Spawn (or reuse) an in-process background task running ``execute_search_pipeline``."""
        existing = self._tasks.get(query_id)
        if existing is not None and not existing.done():
            return existing

        async def _forward_progress(event: dict[str, Any]) -> None:
            self._publish(query_id, event)
            if progress_cb is not None:
                res = progress_cb(event)
                if asyncio.iscoroutine(res):
                    await res

        async def _runner() -> CrawlSummary:
            try:
                return await execute_search_pipeline(
                    session_factory,
                    query_id,
                    adapters,
                    embedder,
                    reranker=reranker,
                    progress_cb=_forward_progress,
                    force_refresh=force_refresh,
                    settings=settings,
                )
            except Exception as exc:
                self._publish(
                    query_id,
                    {
                        "state": "failed",
                        "query_id": str(query_id),
                        "error": str(exc),
                    },
                )
                logger.error("background_crawl_failed", query_id=str(query_id), error=str(exc))
                raise
            finally:
                self._tasks.pop(query_id, None)

        task = asyncio.create_task(_runner(), name=f"crawl-{query_id}")
        self._tasks[query_id] = task
        return task

    async def shutdown(self) -> None:
        """Cancel and await any outstanding background crawl tasks."""
        active = [t for t in self._tasks.values() if not t.done()]
        for task in active:
            task.cancel()
        if active:
            await asyncio.gather(*active, return_exceptions=True)
        self._tasks.clear()


async def _find_due_watches(session: AsyncSession, ref_now: datetime) -> list[tuple[int, UUID]]:
    rows = (
        await session.execute(
            select(QueryWatch.id, QueryWatch.query_id)
            .where(
                QueryWatch.enabled.is_(True),
                or_(QueryWatch.next_run_at.is_(None), QueryWatch.next_run_at <= ref_now),
            )
            .order_by(QueryWatch.next_run_at.asc().nulls_first(), QueryWatch.id.asc())
        )
    ).all()
    return [(int(row[0]), row[1]) for row in rows]


async def run_due_watches(
    session_factory: SessionFactory | None = None,
    *,
    adapters: Sequence[SourceAdapter] | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    settings: Settings | None = None,
    now: datetime | None = None,
) -> list[WatchRun]:
    """Execute incremental crawls and record WatchRun deltas for all enabled due QueryWatch entries (S2)."""
    cfg = settings if settings is not None else get_settings()
    factory: SessionFactory = session_factory if session_factory is not None else get_session_factory()
    ref_now = now if now is not None else datetime.now(UTC)

    async with factory() as session:
        due_watches = await _find_due_watches(session, ref_now)

    if not due_watches:
        return []

    owned_http: ScholarlyHttpClient | None = None
    try:
        if adapters is not None:
            active_adapters: Sequence[SourceAdapter] = adapters
        else:
            owned_http = ScholarlyHttpClient(settings=cfg)
            active_adapters = build_default_adapters(owned_http, settings=cfg)

        active_embedder: Embedder = embedder if embedder is not None else FastEmbedder()
        completed_runs: list[WatchRun] = []

        for watch_id, query_id in due_watches:
            try:
                async with factory() as pre_session:
                    query_obj = await pre_session.get(Query, query_id)
                    if query_obj is None:
                        continue
                    prev_ver = (
                        await pre_session.execute(
                            select(DatasetVersion)
                            .where(DatasetVersion.query_id == query_id)
                            .order_by(DatasetVersion.version_num.desc())
                            .limit(1)
                        )
                    ).scalar_one_or_none()
                    prev_version_id = prev_ver.id if prev_ver is not None else None
                    inc_since = query_obj.last_crawled_at.date() if query_obj.last_crawled_at is not None else None

                summary = await execute_search_pipeline(
                    factory,
                    query_id,
                    active_adapters,
                    active_embedder,
                    reranker=reranker,
                    force_refresh=True,
                    incremental_since=inc_since,
                    settings=cfg,
                )
                if summary.version_id is None:
                    continue

                async with factory() as post_session:
                    watch_run = await record_watch_delta(
                        post_session,
                        watch_id=watch_id,
                        prev_version_id=prev_version_id,
                        new_version_id=summary.version_id,
                    )
                    await post_session.commit()

                logger.info(
                    "watch_incremental_completed",
                    watch_id=watch_id,
                    query_id=str(query_id),
                    version_num=summary.version_num,
                    new_papers_count=watch_run.new_papers_count,
                    report=f"{watch_run.new_papers_count} new papers",
                )
                completed_runs.append(watch_run)
            except Exception as exc:
                logger.error(
                    "watch_incremental_failed",
                    watch_id=watch_id,
                    query_id=str(query_id),
                    error=str(exc),
                )

        return completed_runs
    finally:
        if owned_http is not None:
            await owned_http.aclose()


async def process_pending_crawl_jobs(
    session_factory: SessionFactory | None = None,
    *,
    adapters: Sequence[SourceAdapter] | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    settings: Settings | None = None,
) -> list[CrawlSummary]:
    """Process any DB-queued ``crawl_jobs`` rows currently in ``pending`` status."""
    cfg = settings if settings is not None else get_settings()
    factory: SessionFactory = session_factory if session_factory is not None else get_session_factory()

    async with factory() as session:
        pending_qids = list(
            (await session.execute(select(CrawlJob.query_id).where(CrawlJob.status == "pending").distinct()))
            .scalars()
            .all()
        )

    if not pending_qids:
        return []

    owned_http: ScholarlyHttpClient | None = None
    try:
        if adapters is not None:
            active_adapters: Sequence[SourceAdapter] = adapters
        else:
            owned_http = ScholarlyHttpClient(settings=cfg)
            active_adapters = build_default_adapters(owned_http, settings=cfg)

        active_embedder: Embedder = embedder if embedder is not None else FastEmbedder()
        summaries: list[CrawlSummary] = []

        for qid in pending_qids:
            try:
                summary = await execute_search_pipeline(
                    factory,
                    qid,
                    active_adapters,
                    active_embedder,
                    reranker=reranker,
                    settings=cfg,
                )
                summaries.append(summary)
            except Exception as exc:
                logger.error("pending_crawl_job_failed", query_id=str(qid), error=str(exc))

        return summaries
    finally:
        if owned_http is not None:
            await owned_http.aclose()


async def run_worker_loop(
    *,
    poll_interval_seconds: float = 30.0,
    stop_event: asyncio.Event | None = None,
    max_iterations: int | None = None,
    session_factory: SessionFactory | None = None,
    adapters: Sequence[SourceAdapter] | None = None,
    embedder: Embedder | None = None,
    reranker: Reranker | None = None,
    settings: Settings | None = None,
) -> None:
    """Poll DB for pending crawl jobs and due watched queries until stopped."""
    cfg = settings if settings is not None else get_settings()
    factory: SessionFactory = session_factory if session_factory is not None else get_session_factory()
    ev = stop_event if stop_event is not None else asyncio.Event()
    safe_interval = max(0.1, float(poll_interval_seconds))

    owned_http: ScholarlyHttpClient | None = None
    try:
        if adapters is not None:
            active_adapters: Sequence[SourceAdapter] = adapters
        else:
            owned_http = ScholarlyHttpClient(settings=cfg)
            active_adapters = build_default_adapters(owned_http, settings=cfg)

        active_embedder: Embedder = embedder if embedder is not None else FastEmbedder()
        iteration = 0
        logger.info("worker_started", poll_interval_seconds=safe_interval)

        while not ev.is_set():
            iteration += 1
            await process_pending_crawl_jobs(
                factory,
                adapters=active_adapters,
                embedder=active_embedder,
                reranker=reranker,
                settings=cfg,
            )
            await run_due_watches(
                factory,
                adapters=active_adapters,
                embedder=active_embedder,
                reranker=reranker,
                settings=cfg,
            )
            if max_iterations is not None and iteration >= max_iterations:
                break
            try:
                await asyncio.wait_for(ev.wait(), timeout=safe_interval)
            except TimeoutError:
                continue

        logger.info("worker_stopped", iterations=iteration)
    finally:
        if owned_http is not None:
            await owned_http.aclose()
