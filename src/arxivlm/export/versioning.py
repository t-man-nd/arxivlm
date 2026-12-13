"""Immutable dataset snapshot creation and historical version retrieval (S2)."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from arxivlm.core.errors import NotFoundError
from arxivlm.core.logging import get_logger
from arxivlm.core.schemas import PaperOut
from arxivlm.db.models import (
    Author,
    DatasetVersion,
    DatasetVersionItem,
    Paper,
    PaperAuthor,
    Query,
    QueryResult,
)

logger = get_logger(__name__)


async def create_dataset_snapshot(
    session: AsyncSession,
    query_id: UUID,
) -> DatasetVersion:
    """Freeze current ``in_dataset=True`` query results into an immutable ``DatasetVersion`` snapshot."""
    query_exists = await session.get(Query, query_id)
    if query_exists is None:
        raise NotFoundError(f"Query {query_id} not found")

    prev_version = (
        await session.execute(select(func.max(DatasetVersion.version_num)).where(DatasetVersion.query_id == query_id))
    ).scalar_one_or_none()
    next_version_num = (prev_version or 0) + 1

    ranked_rows = (
        await session.execute(
            select(QueryResult, Paper.content_hash)
            .join(Paper, Paper.id == QueryResult.paper_id)
            .where(QueryResult.query_id == query_id, QueryResult.in_dataset.is_(True))
            .order_by(QueryResult.rank.asc(), QueryResult.paper_id.asc())
        )
    ).all()

    manifest_entries: list[str] = []
    frozen_items: list[tuple[UUID, int, float | None, float | None]] = []
    for idx, (qr, content_hash) in enumerate(ranked_rows, start=1):
        rank_val = qr.rank if qr.rank is not None else idx
        hash_hex = bytes(content_hash).hex()
        manifest_entries.append(f"{qr.paper_id}:{hash_hex}:{rank_val}")
        frozen_items.append((qr.paper_id, rank_val, qr.rrf_score, qr.cosine))

    manifest_entries.sort()
    sha256_manifest = hashlib.sha256("\n".join(manifest_entries).encode("utf-8")).hexdigest()

    version = DatasetVersion(
        query_id=query_id,
        version_num=next_version_num,
        paper_count=len(frozen_items),
        sha256_manifest=sha256_manifest,
    )
    session.add(version)
    await session.flush()

    if frozen_items:
        item_values = [
            {
                "version_id": version.id,
                "paper_id": paper_id,
                "rank": rank_val,
                "rrf_score": rrf_score,
                "cosine": cosine,
            }
            for paper_id, rank_val, rrf_score, cosine in frozen_items
        ]
        await session.execute(pg_insert(DatasetVersionItem).values(item_values))
        await session.flush()

    logger.info(
        "dataset_snapshot_created",
        query_id=str(query_id),
        version_id=version.id,
        version_num=version.version_num,
        paper_count=version.paper_count,
        sha256_manifest=version.sha256_manifest,
    )
    return version


async def get_version_papers(
    session: AsyncSession,
    query_id: UUID,
    version_num: int | None = None,
) -> list[PaperOut]:
    """Retrieve the exact frozen ranked papers for ``version_num`` (or the latest snapshot if ``None``)."""
    version_stmt = select(DatasetVersion).where(DatasetVersion.query_id == query_id)
    if version_num is not None:
        version_stmt = version_stmt.where(DatasetVersion.version_num == version_num)
    else:
        version_stmt = version_stmt.order_by(DatasetVersion.version_num.desc()).limit(1)

    version = (await session.execute(version_stmt)).scalar_one_or_none()
    if version is None:
        detail = f"version {version_num}" if version_num is not None else "latest version"
        raise NotFoundError(f"DatasetVersion ({detail}) not found for query {query_id}")

    item_rows = (
        await session.execute(
            select(DatasetVersionItem, Paper)
            .join(Paper, Paper.id == DatasetVersionItem.paper_id)
            .where(DatasetVersionItem.version_id == version.id)
            .order_by(DatasetVersionItem.rank.asc(), DatasetVersionItem.paper_id.asc())
        )
    ).all()

    if not item_rows:
        return []

    paper_ids = [paper.id for _, paper in item_rows]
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
            rank=item.rank,
            rrf_score=item.rrf_score,
            cosine=item.cosine,
            rerank_score=None,
        )
        for item, paper in item_rows
    ]
