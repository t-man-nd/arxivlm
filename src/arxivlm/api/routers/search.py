"""Search pipeline, SSE progress stream, ranked papers, SQL stats, S2 versions, and Polars export routes."""

from __future__ import annotations

import asyncio
import json
from collections import defaultdict
from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal
from uuid import UUID

from fastapi import APIRouter, Response, status
from fastapi import Query as QueryParam
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from arxivlm.api.deps import AppContainer, ContainerDep, SessionDep
from arxivlm.core.errors import NotFoundError
from arxivlm.core.logging import get_logger
from arxivlm.core.schemas import (
    DatasetVersionOut,
    PaperOut,
    QueryFilters,
    SearchStatus,
)
from arxivlm.db.models import (
    Author,
    CrawlJob,
    DatasetVersion,
    Paper,
    PaperAuthor,
    Query,
    QueryResult,
)
from arxivlm.export.dataset import ExportFormat, export_query_dataset
from arxivlm.export.versioning import get_version_papers
from arxivlm.llm.tools import compute_dataset_stats
from arxivlm.pipeline.crawler import CoverageCheckResult, check_local_coverage
from arxivlm.pipeline.planner import get_or_create_planned_query

logger = get_logger(__name__)

router = APIRouter(tags=["search"])

_EXPORT_MEDIA_TYPES: dict[str, str] = {
    "parquet": "application/vnd.apache.parquet",
    "csv": "text/csv; charset=utf-8",
    "jsonl": "application/x-ndjson; charset=utf-8",
}


class SearchRequest(BaseModel):
    """Payload for ``POST /search``."""

    query: str = Field(min_length=1)
    filters: QueryFilters | None = None
    year_from: int | None = None
    year_to: int | None = None
    max_papers: int = Field(default=10_000, ge=1, le=10_000)
    force_refresh: bool = False
    wait: bool = False


async def build_search_status(
    session: AsyncSession,
    container: AppContainer,
    query_id: UUID,
) -> SearchStatus:
    """Compute current ``SearchStatus`` from Postgres state and in-flight ``BackgroundTaskRunner``."""
    query_obj = await session.get(Query, query_id)
    if query_obj is None:
        raise NotFoundError(f"Query {query_id} not found")

    jobs = list((await session.execute(select(CrawlJob).where(CrawlJob.query_id == query_id))).scalars().all())
    per_source_fetched: dict[str, int] = {job.source: int(job.fetched) for job in jobs}
    failed_sources: list[str] = [job.source for job in jobs if job.status == "failed"]

    latest_ver = (
        await session.execute(
            select(DatasetVersion)
            .where(DatasetVersion.query_id == query_id)
            .order_by(DatasetVersion.version_num.desc())
            .limit(1)
        )
    ).scalar_one_or_none()

    in_dataset_count = int(
        (
            await session.execute(
                select(func.count())
                .select_from(QueryResult)
                .where(QueryResult.query_id == query_id, QueryResult.in_dataset.is_(True))
            )
        ).scalar()
        or 0
    )

    running = container.task_runner.is_running(query_id)
    latest_ev = container.task_runner.get_latest_event(query_id)
    ev_state = str(latest_ev.get("state")) if latest_ev and latest_ev.get("state") else None

    state: Literal["planning", "crawling", "indexing", "ready", "failed"]
    if running:
        if ev_state == "indexing":
            state = "indexing"
        elif ev_state == "planning":
            state = "planning"
        else:
            state = "crawling"
    elif ev_state == "failed" and latest_ver is None:
        state = "failed"
    elif latest_ver is not None or query_obj.last_crawled_at is not None:
        state = "ready"
    elif any(job.status == "running" for job in jobs):
        state = "crawling"
    elif jobs and all(job.status == "failed" for job in jobs):
        state = "failed"
    else:
        state = "planning"

    if latest_ev and isinstance(latest_ev.get("per_source_fetched"), dict) and not per_source_fetched:
        per_source_fetched = {str(k): int(v) for k, v in latest_ev["per_source_fetched"].items()}

    if latest_ver is not None and not running:
        paper_count = int(latest_ver.paper_count)
    elif in_dataset_count > 0:
        paper_count = in_dataset_count
    elif latest_ev and isinstance(latest_ev.get("paper_count"), int):
        paper_count = int(latest_ev["paper_count"])
    else:
        paper_count = 0

    partial = bool(failed_sources) or state in ("crawling", "indexing")
    return SearchStatus(
        query_id=query_id,
        state=state,
        partial=partial,
        paper_count=paper_count,
        per_source_fetched=per_source_fetched,
        failed_sources=failed_sources,
        latest_version=latest_ver.version_num if latest_ver is not None else None,
    )


async def _load_live_in_dataset_papers(
    session: AsyncSession,
    query_id: UUID,
) -> list[PaperOut]:
    """Fallback reader for ``in_dataset=True`` papers before the initial S2 snapshot finishes."""
    rows = (
        await session.execute(
            select(QueryResult, Paper)
            .join(Paper, Paper.id == QueryResult.paper_id)
            .where(QueryResult.query_id == query_id, QueryResult.in_dataset.is_(True))
            .order_by(func.coalesce(QueryResult.rank, 1_000_000).asc(), Paper.id.asc())
        )
    ).all()
    if not rows:
        return []

    paper_ids = [paper.id for _, paper in rows]
    authors_by_paper: dict[UUID, list[str]] = defaultdict(list)
    author_rows = (
        await session.execute(
            select(PaperAuthor.paper_id, Author.display_name)
            .join(Author, Author.id == PaperAuthor.author_id)
            .where(PaperAuthor.paper_id.in_(paper_ids))
            .order_by(PaperAuthor.paper_id, PaperAuthor.position.asc())
        )
    ).all()
    for pid, display_name in author_rows:
        authors_by_paper[pid].append(display_name)

    return [
        PaperOut(
            id=paper.id,
            title=paper.title,
            abstract=paper.abstract,
            first_published=paper.first_published,
            date_source=paper.date_source,
            authors=authors_by_paper.get(paper.id, []),
            doi=paper.doi,
            arxiv_id=paper.arxiv_id,
            pmid=paper.pmid,
            openalex_id=paper.openalex_id,
            s2_id=paper.s2_id,
            venue=paper.venue,
            citation_count=paper.citation_count,
            sources=list(paper.sources or []),
            rank=qr.rank,
            rrf_score=qr.rrf_score,
            cosine=qr.cosine,
            rerank_score=qr.rerank_score,
        )
        for qr, paper in rows
    ]


@router.post("/search", response_model=SearchStatus)
async def start_search(
    req: SearchRequest,
    response: Response,
    container: ContainerDep,
) -> SearchStatus:
    """Plan query, evaluate local coverage, and return cached dataset (200) or run/enqueue fan-out crawl (200/202)."""
    cfg = container.settings
    clamped_max = max(1, min(req.max_papers, cfg.max_papers, 10_000))
    eff_filters = req.filters.model_copy(deep=True) if req.filters is not None else QueryFilters()
    if req.year_from is not None:
        eff_filters.year_from = req.year_from
    if req.year_to is not None:
        eff_filters.year_to = req.year_to

    factory = container.get_session_factory()
    async with factory() as session:
        query_row, plan, reused = await get_or_create_planned_query(
            session,
            req.query,
            filters=eff_filters,
            max_papers=clamped_max,
            llm_client=container.get_llm_client(),
            settings=cfg,
        )
        if reused and plan.max_papers != clamped_max:
            plan.max_papers = clamped_max
            query_row.plan = plan.model_dump(mode="json")

        cov = (
            await check_local_coverage(session, query_row, container.get_embedder(), settings=cfg)
            if not req.force_refresh
            else CoverageCheckResult(cache_hit=False)
        )
        query_id = query_row.id
        await session.commit()

    if cov.cache_hit and cov.latest_version_num is not None:
        response.status_code = status.HTTP_200_OK
        return SearchStatus(
            query_id=query_id,
            state="ready",
            partial=False,
            paper_count=cov.in_dataset_count,
            latest_version=cov.latest_version_num,
        )

    crawl_task = container.task_runner.enqueue_crawl(
        session_factory=factory,
        query_id=query_id,
        adapters=container.get_adapters(),
        embedder=container.get_embedder(),
        reranker=container.get_reranker(),
        force_refresh=req.force_refresh,
        settings=cfg,
    )

    if req.wait:
        summary = await crawl_task
        response.status_code = status.HTTP_200_OK
        return SearchStatus(
            query_id=query_id,
            state="ready",
            partial=summary.partial,
            paper_count=summary.unique_relevant_count,
            per_source_fetched=summary.fetched_per_source,
            failed_sources=summary.failed_sources,
            latest_version=summary.version_num,
        )

    response.status_code = status.HTTP_202_ACCEPTED
    return SearchStatus(
        query_id=query_id,
        state="crawling",
        partial=True,
        paper_count=cov.in_dataset_count,
        latest_version=cov.latest_version_num,
    )


@router.get("/search/{query_id}", response_model=SearchStatus)
async def get_search_status(
    query_id: UUID,
    session: SessionDep,
    container: ContainerDep,
) -> SearchStatus:
    """Return current progress or completion status for a search query."""
    return await build_search_status(session, container, query_id)


@router.get("/search/{query_id}/events")
async def stream_search_events(
    query_id: UUID,
    container: ContainerDep,
) -> StreamingResponse:
    """Stream real-time Server-Sent Events (`planning -> crawling -> indexing -> ready`) for ``query_id``."""
    factory = container.get_session_factory()
    async with factory() as session:
        initial_status = await build_search_status(session, container, query_id)

    async def _event_generator() -> AsyncIterator[str]:
        queue = container.task_runner.subscribe(query_id)
        try:
            init_payload = initial_status.model_dump(mode="json")
            yield f"event: progress\ndata: {json.dumps(init_payload)}\n\n"

            if initial_status.state in ("ready", "failed") and not container.task_runner.is_running(query_id):
                return

            while True:
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=10.0)
                except TimeoutError:
                    yield ": keepalive\n\n"
                    async with factory() as check_session:
                        cur = await build_search_status(check_session, container, query_id)
                    if cur.state in ("ready", "failed") and not container.task_runner.is_running(query_id):
                        cur_payload = cur.model_dump(mode="json")
                        yield f"event: progress\ndata: {json.dumps(cur_payload)}\n\n"
                        return
                    continue

                yield f"event: progress\ndata: {json.dumps(ev, default=str)}\n\n"
                if ev.get("state") in ("ready", "failed"):
                    return
        finally:
            container.task_runner.unsubscribe(query_id, queue)

    return StreamingResponse(
        _event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/search/{query_id}/papers")
async def list_search_papers(
    query_id: UUID,
    session: SessionDep,
    page: Annotated[int, QueryParam(ge=1)] = 1,
    page_size: Annotated[int, QueryParam(ge=1, le=500)] = 50,
    sort: Annotated[Literal["rank", "year", "citations"], QueryParam()] = "rank",
    version: Annotated[int | None, QueryParam(ge=1)] = None,
) -> dict[str, Any]:
    """List ranked papers in the query's dataset with pagination, sorting, and optional S2 version pinning."""
    query_obj = await session.get(Query, query_id)
    if query_obj is None:
        raise NotFoundError(f"Query {query_id} not found")

    try:
        papers = await get_version_papers(session, query_id, version_num=version)
    except NotFoundError:
        if version is not None:
            raise
        papers = await _load_live_in_dataset_papers(session, query_id)

    if sort == "year":
        papers = sorted(
            papers,
            key=lambda p: (
                -(p.first_published.toordinal() if p.first_published is not None else -1),
                p.rank if p.rank is not None else 1_000_000,
            ),
        )
    elif sort == "citations":
        papers = sorted(
            papers,
            key=lambda p: (
                -(p.citation_count if p.citation_count is not None else -1),
                p.rank if p.rank is not None else 1_000_000,
            ),
        )

    total = len(papers)
    start = (page - 1) * page_size
    sliced = papers[start : start + page_size]

    return {
        "query_id": str(query_id),
        "version": version,
        "total": total,
        "page": page,
        "page_size": page_size,
        "items": [p.model_dump(mode="json") for p in sliced],
    }


@router.get("/search/{query_id}/stats")
async def get_search_stats(
    query_id: UUID,
    session: SessionDep,
    version: Annotated[int | None, QueryParam(ge=1)] = None,
    k: Annotated[int, QueryParam(ge=1, le=20)] = 6,
) -> dict[str, Any]:
    """Return pre-computed SQL statistics and pure-numpy k-means topic clusters for the query dataset."""
    return await compute_dataset_stats(session, query_id, version_num=version, k_clusters=k)


@router.get("/search/{query_id}/versions")
async def list_search_versions(
    query_id: UUID,
    session: SessionDep,
) -> dict[str, Any]:
    """List immutable dataset snapshots (`version_num`, `paper_count`, `sha256_manifest`) for ``query_id`` (S2)."""
    query_obj = await session.get(Query, query_id)
    if query_obj is None:
        raise NotFoundError(f"Query {query_id} not found")

    rows = (
        (
            await session.execute(
                select(DatasetVersion)
                .where(DatasetVersion.query_id == query_id)
                .order_by(DatasetVersion.version_num.asc())
            )
        )
        .scalars()
        .all()
    )
    versions = [DatasetVersionOut.model_validate(row).model_dump(mode="json") for row in rows]
    return {
        "query_id": str(query_id),
        "versions": versions,
    }


@router.get("/search/{query_id}/dataset")
async def download_search_dataset(
    query_id: UUID,
    session: SessionDep,
    container: ContainerDep,
    format: Annotated[ExportFormat, QueryParam()] = "parquet",
    version: Annotated[int | None, QueryParam(ge=1)] = None,
) -> FileResponse:
    """Export and download the query's dataset (latest or pinned ``version``) as Parquet (zstd), CSV, or JSONL."""
    file_path = await export_query_dataset(
        session,
        query_id,
        fmt=format,
        version_num=version,
        settings=container.settings,
    )
    media_type = _EXPORT_MEDIA_TYPES.get(format, "application/octet-stream")
    return FileResponse(
        path=file_path,
        media_type=media_type,
        filename=file_path.name,
    )
