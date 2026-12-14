"""Saved watch query configuration, listing, and manual incremental run routes (S2)."""

from __future__ import annotations

from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Body, status
from pydantic import BaseModel, Field
from sqlalchemy import select

from arxivlm.api.deps import ContainerDep, SessionDep
from arxivlm.core.errors import NotFoundError
from arxivlm.core.schemas import WatchOut
from arxivlm.db.models import DatasetVersion, Query, QueryWatch, WatchRun
from arxivlm.pipeline.crawler import execute_search_pipeline
from arxivlm.pipeline.watch import (
    create_or_update_watch,
    list_watches,
    record_watch_delta,
)

router = APIRouter(tags=["watches"])


class WatchConfigRequest(BaseModel):
    """Payload for ``POST /queries/{query_id}/watch``."""

    interval_hours: int = Field(default=168, ge=1, le=8760)
    enabled: bool = True


@router.post(
    "/queries/{query_id}/watch",
    response_model=WatchOut,
    status_code=status.HTTP_201_CREATED,
)
async def configure_query_watch(
    query_id: UUID,
    session: SessionDep,
    payload: Annotated[WatchConfigRequest | None, Body()] = None,
) -> WatchOut:
    """Create or update a scheduled incremental crawl watch for ``query_id`` (S2)."""
    cfg = payload if payload is not None else WatchConfigRequest()
    watch = await create_or_update_watch(
        session,
        query_id,
        interval_hours=cfg.interval_hours,
        enabled=cfg.enabled,
    )
    latest_run = (
        await session.execute(
            select(WatchRun)
            .where(WatchRun.watch_id == watch.id)
            .order_by(WatchRun.ran_at.desc(), WatchRun.id.desc())
            .limit(1)
        )
    ).scalar_one_or_none()
    await session.commit()

    return WatchOut(
        id=watch.id,
        query_id=watch.query_id,
        interval_hours=watch.interval_hours,
        enabled=watch.enabled,
        last_run_at=watch.last_run_at,
        next_run_at=watch.next_run_at,
        latest_new_papers_count=latest_run.new_papers_count if latest_run is not None else 0,
    )


@router.get("/watches")
async def get_watches(
    session: SessionDep,
    enabled_only: bool = False,
) -> dict[str, Any]:
    """List saved query watches and their latest discovered new-paper counts (S2)."""
    items = await list_watches(session, enabled_only=enabled_only)
    return {
        "watches": [item.model_dump(mode="json") for item in items],
    }


@router.post("/watches/{watch_id}/run")
async def trigger_watch_run(
    watch_id: int,
    container: ContainerDep,
) -> dict[str, Any]:
    """Execute an immediate incremental crawl for ``watch_id`` and record newly discovered papers (S2)."""
    factory = container.get_session_factory()
    async with factory() as pre_session:
        watch = await pre_session.get(QueryWatch, watch_id)
        if watch is None:
            raise NotFoundError(f"QueryWatch {watch_id} not found")
        query_obj = await pre_session.get(Query, watch.query_id)
        if query_obj is None:
            raise NotFoundError(f"Query {watch.query_id} not found")

        prev_ver = (
            await pre_session.execute(
                select(DatasetVersion)
                .where(DatasetVersion.query_id == watch.query_id)
                .order_by(DatasetVersion.version_num.desc())
                .limit(1)
            )
        ).scalar_one_or_none()
        prev_version_id = prev_ver.id if prev_ver is not None else None
        inc_since = query_obj.last_crawled_at.date() if query_obj.last_crawled_at is not None else None
        target_query_id = watch.query_id

    summary = await execute_search_pipeline(
        factory,
        target_query_id,
        container.get_adapters(),
        container.get_embedder(),
        reranker=container.get_reranker(),
        force_refresh=True,
        incremental_since=inc_since,
        settings=container.settings,
    )
    if summary.version_id is None:
        raise NotFoundError(f"Snapshot creation failed during watch run for query {target_query_id}")

    async with factory() as post_session:
        watch_run = await record_watch_delta(
            post_session,
            watch_id=watch_id,
            prev_version_id=prev_version_id,
            new_version_id=summary.version_id,
        )
        await post_session.commit()

        return {
            "id": watch_run.id,
            "watch_id": watch_run.watch_id,
            "query_id": str(target_query_id),
            "version_id": watch_run.version_id,
            "version_num": summary.version_num,
            "new_papers_count": watch_run.new_papers_count,
            "new_paper_ids": [str(pid) for pid in watch_run.new_paper_ids],
            "report": f"{watch_run.new_papers_count} new papers",
            "ran_at": watch_run.ran_at.isoformat() if watch_run.ran_at else None,
        }
