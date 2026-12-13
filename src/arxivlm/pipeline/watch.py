"""Saved watch query configuration and incremental dataset delta tracking (S2)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from arxivlm.core.errors import NotFoundError
from arxivlm.core.logging import get_logger
from arxivlm.core.schemas import WatchOut
from arxivlm.db.models import DatasetVersion, DatasetVersionItem, Query, QueryWatch, WatchRun

logger = get_logger(__name__)


async def create_or_update_watch(
    session: AsyncSession,
    query_id: UUID,
    interval_hours: int = 168,
    enabled: bool = True,
) -> QueryWatch:
    """Create or update a scheduled incremental watch for a saved query."""
    if interval_hours < 1:
        raise ValueError("interval_hours must be >= 1")

    query_obj = await session.get(Query, query_id)
    if query_obj is None:
        raise NotFoundError(f"Query {query_id} not found")

    now = datetime.now(UTC)
    watch = (await session.execute(select(QueryWatch).where(QueryWatch.query_id == query_id))).scalar_one_or_none()

    if watch is None:
        next_run = (now + timedelta(hours=interval_hours)) if enabled else None
        watch = QueryWatch(
            query_id=query_id,
            interval_hours=interval_hours,
            enabled=enabled,
            next_run_at=next_run,
        )
        session.add(watch)
    else:
        watch.interval_hours = interval_hours
        watch.enabled = enabled
        base_time = watch.last_run_at or now
        watch.next_run_at = (base_time + timedelta(hours=interval_hours)) if enabled else None

    await session.flush()
    logger.info(
        "watch_configured",
        query_id=str(query_id),
        watch_id=watch.id,
        interval_hours=watch.interval_hours,
        enabled=watch.enabled,
    )
    return watch


async def record_watch_delta(
    session: AsyncSession,
    watch_id: int,
    prev_version_id: int | None,
    new_version_id: int,
) -> WatchRun:
    """Compute newly added papers between two dataset snapshots and record an immutable ``WatchRun``."""
    watch = await session.get(QueryWatch, watch_id)
    if watch is None:
        raise NotFoundError(f"QueryWatch {watch_id} not found")

    new_version = await session.get(DatasetVersion, new_version_id)
    if new_version is None:
        raise NotFoundError(f"DatasetVersion {new_version_id} not found")

    new_paper_ids = list(
        (
            await session.execute(
                select(DatasetVersionItem.paper_id)
                .where(DatasetVersionItem.version_id == new_version_id)
                .order_by(DatasetVersionItem.rank.asc(), DatasetVersionItem.paper_id.asc())
            )
        )
        .scalars()
        .all()
    )

    prev_set: set[UUID] = set()
    if prev_version_id is not None:
        prev_version = await session.get(DatasetVersion, prev_version_id)
        if prev_version is None:
            raise NotFoundError(f"DatasetVersion {prev_version_id} not found")
        prev_ids = (
            (
                await session.execute(
                    select(DatasetVersionItem.paper_id).where(DatasetVersionItem.version_id == prev_version_id)
                )
            )
            .scalars()
            .all()
        )
        prev_set = set(prev_ids)

    added_ids = [pid for pid in new_paper_ids if pid not in prev_set]
    now = datetime.now(UTC)
    watch.last_run_at = now
    watch.next_run_at = (now + timedelta(hours=watch.interval_hours)) if watch.enabled else None

    run = WatchRun(
        watch_id=watch_id,
        version_id=new_version_id,
        new_papers_count=len(added_ids),
        new_paper_ids=added_ids,
        ran_at=now,
    )
    session.add(run)
    await session.flush()

    logger.info(
        "watch_delta_recorded",
        watch_id=watch_id,
        query_id=str(watch.query_id),
        prev_version_id=prev_version_id,
        new_version_id=new_version_id,
        new_papers_count=run.new_papers_count,
    )
    return run


async def list_watches(
    session: AsyncSession,
    *,
    enabled_only: bool = False,
) -> list[WatchOut]:
    """List saved query watches annotated with their most recent ``new_papers_count``."""
    stmt = select(QueryWatch).order_by(QueryWatch.id.asc())
    if enabled_only:
        stmt = stmt.where(QueryWatch.enabled.is_(True))

    watches = list((await session.execute(stmt)).scalars().all())
    if not watches:
        return []

    watch_ids = [w.id for w in watches]
    run_rows = (
        await session.execute(
            select(WatchRun.watch_id, WatchRun.new_papers_count)
            .where(WatchRun.watch_id.in_(watch_ids))
            .order_by(WatchRun.watch_id.asc(), WatchRun.ran_at.desc(), WatchRun.id.desc())
        )
    ).all()

    latest_count_by_watch: dict[int, int] = {}
    for wid, new_count in run_rows:
        if wid not in latest_count_by_watch:
            latest_count_by_watch[wid] = new_count

    return [
        WatchOut(
            id=w.id,
            query_id=w.query_id,
            interval_hours=w.interval_hours,
            enabled=w.enabled,
            last_run_at=w.last_run_at,
            next_run_at=w.next_run_at,
            latest_new_papers_count=latest_count_by_watch.get(w.id, 0),
        )
        for w in watches
    ]
