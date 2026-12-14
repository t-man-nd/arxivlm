"""Local-first coverage check and dynamic 10k-cap streaming fan-out crawler (M3, D3, S2)."""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from datetime import UTC, date, datetime, timedelta
from typing import Any
from uuid import UUID

import numpy as np
from pydantic import BaseModel, Field
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from arxivlm.core.config import Settings, get_settings
from arxivlm.core.errors import NotFoundError
from arxivlm.core.logging import get_logger
from arxivlm.core.schemas import PaperIn, QueryPlan
from arxivlm.db.models import CrawlJob, DatasetVersion, Query, QueryResult
from arxivlm.export.versioning import create_dataset_snapshot
from arxivlm.pipeline.embed import Embedder, format_paper_text
from arxivlm.pipeline.index import upsert_papers
from arxivlm.search.hybrid import discover_local_candidates, rank_query_dataset
from arxivlm.search.rerank import Reranker
from arxivlm.sources.base import SourceAdapter

logger = get_logger(__name__)

SessionFactory = async_sessionmaker[AsyncSession] | Callable[[], AbstractAsyncContextManager[AsyncSession]]

_COUNT_RELEVANT_CANDIDATES_SQL = text(
    """
    SELECT count(*)
    FROM query_results qr
    JOIN papers p ON p.id = qr.paper_id
    WHERE qr.query_id = :qid
      AND p.embedding IS NOT NULL
      AND (1.0 - (p.embedding <=> CAST(:qvec AS halfvec(384)))) >= :tau
    """
)


class CrawlSummary(BaseModel):
    """Execution summary produced by the streaming fan-out crawler and search pipeline."""

    query_id: UUID
    fetched_per_source: dict[str, int] = Field(default_factory=dict)
    unique_relevant_count: int = 0
    truncated: bool = False
    partial: bool = False
    failed_sources: list[str] = Field(default_factory=list)
    cache_hit: bool = False
    version_num: int | None = None
    version_id: int | None = None


class CoverageCheckResult(BaseModel):
    """Outcome of local-first dataset TTL and minimum coverage check."""

    cache_hit: bool = False
    in_dataset_count: int = 0
    latest_version_num: int | None = None
    latest_version_id: int | None = None
    since_date: date | None = None


def allocate_source_budgets(
    max_papers: int,
    factor: float = 1.5,
    sources: Sequence[str] = (),
) -> dict[str, int]:
    """Split ``int(min(max_papers, 10_000) * factor)`` raw crawl budget evenly across active sources."""
    unique_sources = list(dict.fromkeys(s for s in sources if s))
    if not unique_sources or max_papers <= 0 or factor <= 0.0:
        return {}

    effective_max = min(int(max_papers), 10_000)
    total_budget = int(effective_max * factor)
    base, remainder = divmod(total_budget, len(unique_sources))
    return {src: base + (1 if idx < remainder else 0) for idx, src in enumerate(unique_sources)}


def should_stop_paging(
    page_cosines: Sequence[float],
    tau: float = 0.35,
    min_relevant_ratio: float = 0.20,
    page_index: int = 0,
) -> bool:
    """Return True when paging a source should stop due to empty page or page-2+ relevance < 20%."""
    if not page_cosines:
        return True
    if page_index <= 0:
        return False
    relevant_count = sum(1 for score in page_cosines if score >= tau)
    ratio = relevant_count / len(page_cosines)
    return (ratio + 1e-12) < min_relevant_ratio


async def _emit_progress(
    progress_cb: Callable[[dict[str, Any]], Any] | None,
    payload: dict[str, Any],
) -> None:
    if progress_cb is None:
        return
    result = progress_cb(payload)
    if inspect.isawaitable(result):
        await result


def _format_halfvec(vec: Sequence[float]) -> str:
    return "[" + ",".join(str(float(v)) for v in vec) + "]"


async def check_local_coverage(
    session: AsyncSession,
    query_obj: Query,
    embedder: Embedder | None = None,
    *,
    settings: Settings | None = None,
    now: datetime | None = None,
) -> CoverageCheckResult:
    """Evaluate local dataset freshness (TTL) and minimum paper count for a Query."""
    _ = embedder
    cfg = settings if settings is not None else get_settings()
    ref_now = now if now is not None else datetime.now(UTC)

    in_dataset_count = int(
        (
            await session.execute(
                select(func.count())
                .select_from(QueryResult)
                .where(QueryResult.query_id == query_obj.id, QueryResult.in_dataset.is_(True))
            )
        ).scalar()
        or 0
    )

    latest_ver = (
        await session.execute(
            select(DatasetVersion)
            .where(DatasetVersion.query_id == query_obj.id)
            .order_by(DatasetVersion.version_num.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    latest_ver_num = latest_ver.version_num if latest_ver is not None else None
    latest_ver_id = latest_ver.id if latest_ver is not None else None

    if query_obj.last_crawled_at is None:
        return CoverageCheckResult(
            cache_hit=False,
            in_dataset_count=in_dataset_count,
            latest_version_num=latest_ver_num,
            latest_version_id=latest_ver_id,
            since_date=None,
        )

    last_crawled = (
        query_obj.last_crawled_at
        if query_obj.last_crawled_at.tzinfo is not None
        else query_obj.last_crawled_at.replace(tzinfo=UTC)
    )
    within_ttl = (ref_now - last_crawled) <= timedelta(hours=cfg.cache_ttl_hours)

    if within_ttl and in_dataset_count >= cfg.min_local_coverage:
        return CoverageCheckResult(
            cache_hit=True,
            in_dataset_count=in_dataset_count,
            latest_version_num=latest_ver_num,
            latest_version_id=latest_ver_id,
            since_date=None,
        )

    incremental_since = last_crawled.date() if not within_ttl else None
    return CoverageCheckResult(
        cache_hit=False,
        in_dataset_count=in_dataset_count,
        latest_version_num=latest_ver_num,
        latest_version_id=latest_ver_id,
        since_date=incremental_since,
    )


async def run_fanout_crawl(
    *,
    query_id: UUID,
    plan: QueryPlan,
    adapters: Sequence[SourceAdapter],
    score_fn: Callable[[PaperIn], float],
    on_batch: Callable[[list[PaperIn]], Awaitable[int]],
    tau: float = 0.35,
    min_relevant_ratio: float = 0.20,
    budget_factor: float = 1.5,
    page_size: int = 200,
    since_date: date | None = None,
    initial_cursors: Mapping[str, str | None] | None = None,
    initial_fetched: Mapping[str, int] | None = None,
    on_source_progress: Callable[[str, str, str | None, int, str | None], Any] | None = None,
    progress_cb: Callable[[dict[str, Any]], Any] | None = None,
) -> CrawlSummary:
    """Fan out across scholarly source adapters with dynamic budget redistribution and D3 10k cap."""
    active_adapters = list(adapters)
    if not active_adapters:
        return CrawlSummary(query_id=query_id)

    effective_max = max(1, min(int(plan.max_papers), 10_000))
    safe_page_size = max(1, int(page_size))
    source_names = [adapter.name for adapter in active_adapters]

    budgets = allocate_source_budgets(effective_max, budget_factor, source_names)
    fetched_per_source: dict[str, int] = {
        name: max(0, int((initial_fetched or {}).get(name, 0))) for name in source_names
    }
    for name in source_names:
        if budgets.get(name, 0) < fetched_per_source[name]:
            budgets[name] = fetched_per_source[name]

    estimated_per_source: dict[str, int] = {}
    source_has_more: dict[str, bool] = {name: False for name in source_names}
    source_hit_budget: dict[str, bool] = {name: False for name in source_names}
    finished_sources: set[str] = set()
    waiting_sources: set[str] = set()
    failed_set: set[str] = set()
    unique_relevant_count = 0
    stop_all = False

    cond = asyncio.Condition()
    batch_lock = asyncio.Lock()

    async def _report_source(
        source: str,
        status: str,
        next_cursor: str | None,
        fetched: int,
        error: str | None,
    ) -> None:
        if on_source_progress is not None:
            res = on_source_progress(source, status, next_cursor, fetched, error)
            if inspect.isawaitable(res):
                await res
        await _emit_progress(
            progress_cb,
            {
                "state": "crawling",
                "query_id": str(query_id),
                "source": source,
                "source_status": status,
                "fetched": fetched,
                "per_source_fetched": dict(fetched_per_source),
                "paper_count": unique_relevant_count,
                "partial": len(failed_set) > 0,
                "failed_sources": [s for s in source_names if s in failed_set],
                "error": error,
            },
        )

    def _redistribute_unused_locked(finished_name: str) -> None:
        finished_sources.add(finished_name)
        waiting_sources.discard(finished_name)
        unused = max(0, budgets.get(finished_name, 0) - fetched_per_source[finished_name])
        budgets[finished_name] = fetched_per_source[finished_name]
        recipients = [s for s in source_names if s not in finished_sources]
        if unused > 0 and recipients:
            base_add, rem_add = divmod(unused, len(recipients))
            for idx, rec in enumerate(recipients):
                budgets[rec] = budgets.get(rec, 0) + base_add + (1 if idx < rem_add else 0)
        cond.notify_all()

    async def _crawl_single_source(adapter: SourceAdapter) -> None:
        nonlocal unique_relevant_count, stop_all
        src = adapter.name
        cursor: str | None = (initial_cursors or {}).get(src)
        page_idx = 0

        try:
            while True:
                async with cond:
                    while not stop_all and fetched_per_source[src] >= budgets.get(src, 0):
                        remaining_active = [s for s in source_names if s not in finished_sources]
                        other_running = [s for s in remaining_active if s != src and s not in waiting_sources]
                        if not other_running:
                            source_hit_budget[src] = True
                            finished_sources.add(src)
                            waiting_sources.discard(src)
                            cond.notify_all()
                            break
                        waiting_sources.add(src)
                        try:
                            await cond.wait()
                        finally:
                            waiting_sources.discard(src)

                    if src in finished_sources:
                        break

                    if stop_all:
                        if cursor is not None:
                            source_has_more[src] = True
                        finished_sources.add(src)
                        cond.notify_all()
                        return

                    remaining_budget = budgets[src] - fetched_per_source[src]
                    req_limit = max(1, min(safe_page_size, remaining_budget))

                if src in finished_sources:
                    await _report_source(src, "done", cursor, fetched_per_source[src], None)
                    return

                page = await adapter.search(
                    plan,
                    cursor=cursor,
                    limit=req_limit,
                    since_date=since_date,
                )
                if page.total_estimated is not None:
                    estimated_per_source[src] = max(estimated_per_source.get(src, 0), int(page.total_estimated))

                if not page.items:
                    source_has_more[src] = False
                    await _report_source(src, "done", None, fetched_per_source[src], None)
                    async with cond:
                        _redistribute_unused_locked(src)
                    return

                over_limit = len(page.items) > req_limit
                papers = [adapter.to_paper(raw_item) for raw_item in page.items[:req_limit]]
                page_cosines = [float(score_fn(p)) for p in papers]

                reached_global_cap = False
                async with batch_lock:
                    if not stop_all:
                        new_unique = await on_batch(papers)
                        fetched_per_source[src] += len(papers)
                        unique_relevant_count = new_unique
                        if unique_relevant_count >= effective_max:
                            reached_global_cap = True
                    else:
                        source_has_more[src] = True

                has_next = over_limit or (page.next_cursor is not None and page.next_cursor != cursor)
                source_has_more[src] = has_next

                if reached_global_cap or stop_all:
                    async with cond:
                        stop_all = True
                        finished_sources.add(src)
                        cond.notify_all()
                    await _report_source(
                        src,
                        "done",
                        page.next_cursor if has_next else None,
                        fetched_per_source[src],
                        None,
                    )
                    return

                if not has_next:
                    await _report_source(src, "done", None, fetched_per_source[src], None)
                    async with cond:
                        _redistribute_unused_locked(src)
                    return

                if should_stop_paging(
                    page_cosines,
                    tau=tau,
                    min_relevant_ratio=min_relevant_ratio,
                    page_index=page_idx,
                ):
                    source_has_more[src] = False
                    await _report_source(src, "done", page.next_cursor, fetched_per_source[src], None)
                    async with cond:
                        _redistribute_unused_locked(src)
                    return

                cursor = page.next_cursor
                page_idx += 1
                await _report_source(src, "running", cursor, fetched_per_source[src], None)
                await asyncio.sleep(0)

        except asyncio.CancelledError:
            raise
        except Exception as exc:
            failed_set.add(src)
            logger.warning(
                "fanout_source_error",
                query_id=str(query_id),
                source=src,
                fetched=fetched_per_source[src],
                error=str(exc),
            )
            await _report_source(src, "failed", cursor, fetched_per_source[src], str(exc))
            async with cond:
                _redistribute_unused_locked(src)

    await asyncio.gather(*(_crawl_single_source(adapter) for adapter in active_adapters))

    estimated_total = sum(estimated_per_source.values())
    any_more = any(source_has_more.values())
    any_hit_budget = any(source_hit_budget.values())
    truncated = (unique_relevant_count >= effective_max and (any_more or estimated_total > effective_max)) or (
        any_hit_budget and estimated_total > effective_max
    )
    failed_sources = [name for name in source_names if name in failed_set]

    logger.info(
        "fanout_crawl_completed",
        query_id=str(query_id),
        fetched_per_source=fetched_per_source,
        unique_relevant_count=unique_relevant_count,
        truncated=truncated,
        partial=bool(failed_sources),
        failed_sources=failed_sources,
    )
    return CrawlSummary(
        query_id=query_id,
        fetched_per_source=fetched_per_source,
        unique_relevant_count=min(unique_relevant_count, effective_max),
        truncated=truncated,
        partial=bool(failed_sources),
        failed_sources=failed_sources,
    )


async def execute_search_pipeline(
    session_factory: SessionFactory,
    query_id: UUID,
    adapters: Sequence[SourceAdapter],
    embedder: Embedder,
    reranker: Reranker | None = None,
    progress_cb: Callable[[dict[str, Any]], Any] | None = None,
    force_refresh: bool = False,
    *,
    incremental_since: date | None = None,
    page_size: int = 200,
    settings: Settings | None = None,
) -> CrawlSummary:
    """Orchestrate local coverage check, hybrid discovery, streaming fan-out crawl, RRF ranking, and S2 snapshot."""
    cfg = settings if settings is not None else get_settings()

    async with session_factory() as session:
        query_obj = await session.get(Query, query_id)
        if query_obj is None:
            raise NotFoundError(f"Query {query_id} not found")

        plan = QueryPlan.model_validate(query_obj.plan)
        plan.max_papers = max(1, min(plan.max_papers, cfg.max_papers, 10_000))

        if not force_refresh:
            cov = await check_local_coverage(session, query_obj, embedder, settings=cfg)
            if cov.cache_hit:
                ver_num = cov.latest_version_num
                ver_id = cov.latest_version_id
                if ver_num is None:
                    snapshot = await create_dataset_snapshot(session, query_id)
                    await session.commit()
                    ver_num = snapshot.version_num
                    ver_id = snapshot.id
                await _emit_progress(
                    progress_cb,
                    {
                        "state": "ready",
                        "query_id": str(query_id),
                        "cache_hit": True,
                        "paper_count": cov.in_dataset_count,
                        "version_num": ver_num,
                    },
                )
                return CrawlSummary(
                    query_id=query_id,
                    unique_relevant_count=cov.in_dataset_count,
                    cache_hit=True,
                    version_num=ver_num,
                    version_id=ver_id,
                )
            since_date = cov.since_date
        else:
            since_date = incremental_since

        query_text = plan.semantic_query.strip() or plan.intent.strip() or query_obj.raw_text.strip()
        query_vec = embedder.embed_query(query_text)
        q_arr = np.asarray(query_vec, dtype=np.float64)
        qvec_str = _format_halfvec(query_vec)

        await discover_local_candidates(
            session,
            query_id,
            plan,
            query_vec,
            limit=min(max(plan.max_papers, 2000), 10_000),
        )

        # Prepare per-source CrawlJob records (resuming unfinished cursors if not force_refresh)
        existing_jobs = list(
            (await session.execute(select(CrawlJob).where(CrawlJob.query_id == query_id))).scalars().all()
        )
        jobs_by_source: dict[str, CrawlJob] = {job.source: job for job in existing_jobs}
        initial_cursors: dict[str, str | None] = {}
        initial_fetched: dict[str, int] = {}

        for adapter in adapters:
            src = adapter.name
            job = jobs_by_source.get(src)
            if job is None:
                job = CrawlJob(query_id=query_id, source=src, status="running", cursor=None, fetched=0, error=None)
                session.add(job)
                jobs_by_source[src] = job
            elif not force_refresh and since_date is None and job.status in {"pending", "running"} and job.cursor:
                initial_cursors[src] = job.cursor
                initial_fetched[src] = job.fetched
                job.status = "running"
                job.error = None
            else:
                job.status = "running"
                job.cursor = None
                job.fetched = 0
                job.error = None

        await session.flush()
        job_ids_by_source: dict[str, int] = {src: job.id for src, job in jobs_by_source.items()}
        await session.commit()

    def _score_paper(paper: PaperIn) -> float:
        vec = embedder.embed_query(format_paper_text(paper.title, paper.abstract))
        return float(np.dot(q_arr, np.asarray(vec, dtype=np.float64)))

    async def _on_batch(papers: list[PaperIn]) -> int:
        async with session_factory() as batch_session:
            await upsert_papers(batch_session, papers, embedder, query_id=query_id)
            rel_count = int(
                (
                    await batch_session.execute(
                        _COUNT_RELEVANT_CANDIDATES_SQL,
                        {
                            "qid": query_id,
                            "qvec": qvec_str,
                            "tau": float(cfg.relevance_tau),
                        },
                    )
                ).scalar()
                or 0
            )
            await batch_session.commit()
            return rel_count

    async def _on_source_progress(
        source: str,
        status: str,
        next_cursor: str | None,
        fetched: int,
        error: str | None,
    ) -> None:
        job_id = job_ids_by_source.get(source)
        if job_id is None:
            return
        async with session_factory() as progress_session:
            job_row = await progress_session.get(CrawlJob, job_id)
            if job_row is not None:
                job_row.status = status
                job_row.cursor = next_cursor
                job_row.fetched = fetched
                job_row.error = error
                await progress_session.commit()

    summary = await run_fanout_crawl(
        query_id=query_id,
        plan=plan,
        adapters=adapters,
        score_fn=_score_paper,
        on_batch=_on_batch,
        tau=cfg.relevance_tau,
        min_relevant_ratio=cfg.stop_page_min_relevant_ratio,
        budget_factor=cfg.crawl_budget_factor,
        page_size=page_size,
        since_date=since_date,
        initial_cursors=initial_cursors,
        initial_fetched=initial_fetched,
        on_source_progress=_on_source_progress,
        progress_cb=progress_cb,
    )

    await _emit_progress(
        progress_cb,
        {
            "state": "indexing",
            "query_id": str(query_id),
            "per_source_fetched": dict(summary.fetched_per_source),
            "partial": summary.partial,
            "failed_sources": list(summary.failed_sources),
        },
    )

    async with session_factory() as final_session:
        in_dataset_count = await rank_query_dataset(
            final_session,
            query_id,
            plan,
            query_vec,
            tau=cfg.relevance_tau,
            reranker=reranker,
        )
        refreshed_query = await final_session.get(Query, query_id)
        if refreshed_query is not None:
            refreshed_query.last_crawled_at = datetime.now(UTC)
        snapshot = await create_dataset_snapshot(final_session, query_id)
        await final_session.commit()
        final_ver_num = snapshot.version_num
        final_ver_id = snapshot.id

    summary.unique_relevant_count = in_dataset_count
    summary.version_num = final_ver_num
    summary.version_id = final_ver_id

    await _emit_progress(
        progress_cb,
        {
            "state": "ready",
            "query_id": str(query_id),
            "paper_count": in_dataset_count,
            "partial": summary.partial,
            "truncated": summary.truncated,
            "per_source_fetched": dict(summary.fetched_per_source),
            "failed_sources": list(summary.failed_sources),
            "version_num": final_ver_num,
        },
    )
    return summary


crawl_query = execute_search_pipeline
