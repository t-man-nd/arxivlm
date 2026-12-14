"""Safe parameterized SQL statistics tools and pure-numpy k-means topic clustering (M5, D3)."""

from __future__ import annotations

import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from datetime import date
from typing import Any
from uuid import UUID

import numpy as np
from sqlalchemy import Integer, cast, extract, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from arxivlm.core.errors import NotFoundError
from arxivlm.core.logging import get_logger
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


def kmeans_numpy(
    vectors: np.ndarray[Any, Any],
    k: int = 6,
    *,
    seed: int = 42,
    max_iter: int = 25,
) -> tuple[np.ndarray[Any, Any], np.ndarray[Any, Any]]:
    """Deterministic seeded k-means++ clustering implemented in pure numpy (no scikit-learn)."""
    x = np.asarray(vectors, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D array for kmeans_numpy, got shape {x.shape}")
    n_samples, n_features = x.shape
    if n_samples == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0, n_features), dtype=np.float32)

    eff_k = max(1, min(int(k), n_samples))
    rng = np.random.default_rng(seed)

    # Deterministic k-means++ centroid initialization
    centroids = np.empty((eff_k, n_features), dtype=np.float32)
    first_idx = int(rng.integers(0, n_samples))
    centroids[0] = x[first_idx]
    min_d2 = ((x - centroids[0]) ** 2).sum(axis=1)

    for c_idx in range(1, eff_k):
        total_d2 = float(min_d2.sum())
        if total_d2 > 1e-12:
            probs = min_d2 / total_d2
            probs = probs / probs.sum()
            chosen = int(rng.choice(n_samples, p=probs))
        else:
            chosen = int(rng.integers(0, n_samples))
        centroids[c_idx] = x[chosen]
        new_d2 = ((x - centroids[c_idx]) ** 2).sum(axis=1)
        min_d2 = np.minimum(min_d2, new_d2)

    labels = np.zeros(n_samples, dtype=np.int64)
    safe_iters = max(1, int(max_iter))
    for _ in range(safe_iters):
        dists = ((x[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        new_labels = np.argmin(dists, axis=1).astype(np.int64)
        new_centroids = centroids.copy()
        min_point_dists = dists[np.arange(n_samples), new_labels]

        for c_idx in range(eff_k):
            mask = new_labels == c_idx
            if np.any(mask):
                new_centroids[c_idx] = x[mask].mean(axis=0)
            else:
                farthest_idx = int(np.argmax(min_point_dists))
                new_centroids[c_idx] = x[farthest_idx]
                min_point_dists[farthest_idx] = -1.0

        if np.array_equal(new_labels, labels) and np.allclose(new_centroids, centroids, atol=1e-6):
            labels = new_labels
            centroids = new_centroids
            break
        labels = new_labels
        centroids = new_centroids

    return labels, centroids


def _extract_year(val: Any) -> int | None:
    if isinstance(val, date):
        return val.year
    if isinstance(val, int):
        return val
    if isinstance(val, str) and len(val) >= 4 and val[:4].isdigit():
        return int(val[:4])
    return None


def build_topic_clusters_from_items(
    items: Sequence[Mapping[str, Any]],
    k: int = 6,
    *,
    seed: int = 42,
    recent_cutoff_year: int | None = None,
) -> list[dict[str, Any]]:
    """Cluster dataset items by embedding vector, returning sizes, shares, growth trend, and top 5 representatives."""
    valid_items: list[Mapping[str, Any]] = []
    emb_rows: list[np.ndarray[Any, Any]] = []

    for item in items:
        raw_emb = item.get("embedding")
        if raw_emb is None:
            continue
        arr = np.asarray(raw_emb, dtype=np.float32)
        if arr.ndim == 1 and arr.size > 0:
            valid_items.append(item)
            emb_rows.append(arr)

    if not valid_items:
        return []

    vectors = np.vstack(emb_rows).astype(np.float32)
    labels, centroids = kmeans_numpy(vectors, k=k, seed=seed)
    total = len(valid_items)

    years: list[int | None] = [_extract_year(it.get("first_published")) for it in valid_items]
    known_years = [y for y in years if y is not None]
    if recent_cutoff_year is not None:
        cutoff_year = recent_cutoff_year
    elif known_years:
        max_year = max(known_years)
        median_year = int(round(float(np.median(known_years))))
        cutoff_year = max(max_year - 1, median_year)
    else:
        cutoff_year = date.today().year - 1

    raw_clusters: list[dict[str, Any]] = []
    for orig_cid in range(centroids.shape[0]):
        member_indices = np.where(labels == orig_cid)[0]
        size = int(member_indices.size)
        if size == 0:
            continue

        share_pct = round((size / total) * 100.0, 2)
        member_years = [years[int(i)] for i in member_indices if years[int(i)] is not None]
        if member_years:
            recent_count = sum(1 for y in member_years if y is not None and y >= cutoff_year)
            recent_share_pct = round((recent_count / len(member_years)) * 100.0, 2)
        else:
            recent_share_pct = 0.0
        older_share_pct = round(max(0.0, 100.0 - recent_share_pct), 2)

        if recent_share_pct >= 60.0:
            growth_trend = "growing"
        elif recent_share_pct <= 30.0:
            growth_trend = "declining"
        else:
            growth_trend = "stable"

        member_vecs = vectors[member_indices]
        sq_dists = ((member_vecs - centroids[orig_cid]) ** 2).sum(axis=1)
        top_local_order = np.argsort(sq_dists, kind="stable")[:5]

        representatives: list[dict[str, Any]] = []
        for local_idx in top_local_order:
            global_idx = int(member_indices[int(local_idx)])
            src_item = valid_items[global_idx]
            representatives.append(
                {
                    "id": str(src_item.get("id", "")),
                    "title": str(src_item.get("title", "")),
                    "doi": src_item.get("doi"),
                    "year": years[global_idx],
                }
            )

        raw_clusters.append(
            {
                "_orig_cid": orig_cid,
                "size": size,
                "share_pct": share_pct,
                "recent_share_pct": recent_share_pct,
                "older_share_pct": older_share_pct,
                "recent_cutoff_year": cutoff_year,
                "growth_trend": growth_trend,
                "representative_papers": representatives,
            }
        )

    raw_clusters.sort(key=lambda c: (-int(c["size"]), int(c["_orig_cid"])))
    clusters: list[dict[str, Any]] = []
    for new_cid, entry in enumerate(raw_clusters):
        entry.pop("_orig_cid", None)
        clusters.append({"cluster_id": new_cid, **entry})
    return clusters


async def _resolve_version_id(
    session: AsyncSession,
    query_id: UUID,
    version_num: int | None = None,
) -> int | None:
    """Resolve the pinned or latest ``DatasetVersion.id``, or ``None`` if query has not snapshotted yet."""
    stmt = select(DatasetVersion).where(DatasetVersion.query_id == query_id)
    if version_num is not None:
        stmt = stmt.where(DatasetVersion.version_num == version_num)
    else:
        stmt = stmt.order_by(DatasetVersion.version_num.desc()).limit(1)

    ver = (await session.execute(stmt)).scalar_one_or_none()
    if ver is not None:
        return ver.id

    if version_num is not None:
        raise NotFoundError(f"DatasetVersion (version {version_num}) not found for query {query_id}")

    q_obj = await session.get(Query, query_id)
    if q_obj is None:
        raise NotFoundError(f"Query {query_id} not found")
    return None


async def count_by_year(
    session: AsyncSession,
    query_id: UUID,
    *,
    year_from: int | None = None,
    year_to: int | None = None,
    version_num: int | None = None,
) -> list[dict[str, Any]]:
    """Count papers in the query's dataset grouped by publication year."""
    version_id = await _resolve_version_id(session, query_id, version_num)
    year_expr = cast(extract("year", Paper.first_published), Integer)

    if version_id is not None:
        stmt = (
            select(year_expr.label("yr"), func.count().label("cnt"))
            .select_from(DatasetVersionItem)
            .join(Paper, Paper.id == DatasetVersionItem.paper_id)
            .where(DatasetVersionItem.version_id == version_id, Paper.first_published.is_not(None))
        )
    else:
        stmt = (
            select(year_expr.label("yr"), func.count().label("cnt"))
            .select_from(QueryResult)
            .join(Paper, Paper.id == QueryResult.paper_id)
            .where(
                QueryResult.query_id == query_id,
                QueryResult.in_dataset.is_(True),
                Paper.first_published.is_not(None),
            )
        )

    if year_from is not None:
        stmt = stmt.where(Paper.first_published >= date(int(year_from), 1, 1))
    if year_to is not None:
        stmt = stmt.where(Paper.first_published <= date(int(year_to), 12, 31))

    stmt = stmt.group_by(year_expr).order_by(year_expr.asc())
    rows = (await session.execute(stmt)).all()
    return [{"year": int(row[0]), "count": int(row[1])} for row in rows if row[0] is not None]


async def top_venues(
    session: AsyncSession,
    query_id: UUID,
    *,
    limit: int = 10,
    version_num: int | None = None,
) -> list[dict[str, Any]]:
    """Return top publication venues (journals/conferences) in the query's dataset."""
    safe_limit = max(1, min(int(limit), 100))
    version_id = await _resolve_version_id(session, query_id, version_num)

    if version_id is not None:
        stmt = (
            select(Paper.venue, func.count().label("cnt"))
            .select_from(DatasetVersionItem)
            .join(Paper, Paper.id == DatasetVersionItem.paper_id)
            .where(
                DatasetVersionItem.version_id == version_id,
                Paper.venue.is_not(None),
                func.btrim(Paper.venue) != "",
            )
        )
    else:
        stmt = (
            select(Paper.venue, func.count().label("cnt"))
            .select_from(QueryResult)
            .join(Paper, Paper.id == QueryResult.paper_id)
            .where(
                QueryResult.query_id == query_id,
                QueryResult.in_dataset.is_(True),
                Paper.venue.is_not(None),
                func.btrim(Paper.venue) != "",
            )
        )

    stmt = stmt.group_by(Paper.venue).order_by(func.count().desc(), Paper.venue.asc()).limit(safe_limit)
    rows = (await session.execute(stmt)).all()
    return [{"venue": str(row[0]), "count": int(row[1])} for row in rows if row[0] is not None]


async def top_authors(
    session: AsyncSession,
    query_id: UUID,
    *,
    limit: int = 10,
    version_num: int | None = None,
) -> list[dict[str, Any]]:
    """Return most prolific authors in the query's dataset."""
    safe_limit = max(1, min(int(limit), 100))
    version_id = await _resolve_version_id(session, query_id, version_num)

    if version_id is not None:
        stmt = (
            select(Author.display_name, func.count().label("cnt"))
            .select_from(DatasetVersionItem)
            .join(PaperAuthor, PaperAuthor.paper_id == DatasetVersionItem.paper_id)
            .join(Author, Author.id == PaperAuthor.author_id)
            .where(DatasetVersionItem.version_id == version_id)
        )
    else:
        stmt = (
            select(Author.display_name, func.count().label("cnt"))
            .select_from(QueryResult)
            .join(PaperAuthor, PaperAuthor.paper_id == QueryResult.paper_id)
            .join(Author, Author.id == PaperAuthor.author_id)
            .where(QueryResult.query_id == query_id, QueryResult.in_dataset.is_(True))
        )

    stmt = (
        stmt.group_by(Author.id, Author.display_name)
        .order_by(func.count().desc(), Author.display_name.asc())
        .limit(safe_limit)
    )
    rows = (await session.execute(stmt)).all()
    return [{"author": str(row[0]), "count": int(row[1])} for row in rows if row[0] is not None]


async def source_distribution(
    session: AsyncSession,
    query_id: UUID,
    *,
    version_num: int | None = None,
) -> list[dict[str, Any]]:
    """Count papers contributed by each upstream scholarly source across the query's dataset."""
    version_id = await _resolve_version_id(session, query_id, version_num)

    if version_id is not None:
        subq = (
            select(func.unnest(Paper.sources).label("source"))
            .select_from(DatasetVersionItem)
            .join(Paper, Paper.id == DatasetVersionItem.paper_id)
            .where(DatasetVersionItem.version_id == version_id)
            .subquery()
        )
    else:
        subq = (
            select(func.unnest(Paper.sources).label("source"))
            .select_from(QueryResult)
            .join(Paper, Paper.id == QueryResult.paper_id)
            .where(QueryResult.query_id == query_id, QueryResult.in_dataset.is_(True))
            .subquery()
        )

    stmt = (
        select(subq.c.source, func.count().label("cnt"))
        .where(subq.c.source.is_not(None), subq.c.source != "")
        .group_by(subq.c.source)
        .order_by(func.count().desc(), subq.c.source.asc())
    )
    rows = (await session.execute(stmt)).all()
    return [{"source": str(row[0]), "count": int(row[1])} for row in rows if row[0] is not None]


async def top_cited_papers(
    session: AsyncSession,
    query_id: UUID,
    *,
    limit: int = 10,
    version_num: int | None = None,
) -> list[dict[str, Any]]:
    """Return highest-citation papers within the query's dataset."""
    safe_limit = max(1, min(int(limit), 50))
    version_id = await _resolve_version_id(session, query_id, version_num)

    if version_id is not None:
        rows: Sequence[Any] = (
            await session.execute(
                select(Paper, DatasetVersionItem.rank)
                .select_from(DatasetVersionItem)
                .join(Paper, Paper.id == DatasetVersionItem.paper_id)
                .where(DatasetVersionItem.version_id == version_id)
                .order_by(
                    func.coalesce(Paper.citation_count, -1).desc(),
                    DatasetVersionItem.rank.asc(),
                )
                .limit(safe_limit)
            )
        ).all()
    else:
        rows = (
            await session.execute(
                select(Paper, QueryResult.rank)
                .select_from(QueryResult)
                .join(Paper, Paper.id == QueryResult.paper_id)
                .where(QueryResult.query_id == query_id, QueryResult.in_dataset.is_(True))
                .order_by(
                    func.coalesce(Paper.citation_count, -1).desc(),
                    func.coalesce(QueryResult.rank, 1_000_000).asc(),
                )
                .limit(safe_limit)
            )
        ).all()
    return [
        {
            "id": str(paper.id),
            "title": paper.title,
            "doi": paper.doi,
            "arxiv_id": paper.arxiv_id,
            "venue": paper.venue,
            "year": paper.first_published.year if paper.first_published else None,
            "citation_count": paper.citation_count,
            "rank": rank_val,
        }
        for paper, rank_val in rows
    ]


def _escape_ilike(term: str) -> str:
    escaped = term.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    return f"%{escaped}%"


async def search_within(
    session: AsyncSession,
    query_id: UUID,
    text_query: str = "",
    *,
    limit: int = 10,
    version_num: int | None = None,
) -> list[dict[str, Any]]:
    """Search strictly inside the query's dataset using parameterized FTS + ILIKE matching."""
    cleaned = text_query.strip()
    if not cleaned:
        return []
    safe_limit = max(1, min(int(limit), 50))
    version_id = await _resolve_version_id(session, query_id, version_num)

    tsq = func.websearch_to_tsquery("english", cleaned)
    pattern = _escape_ilike(cleaned)
    match_clause = or_(
        Paper.tsv.op("@@")(tsq),
        Paper.title.ilike(pattern, escape="\\"),
        Paper.abstract.ilike(pattern, escape="\\"),
    )

    if version_id is not None:
        rows: Sequence[Any] = (
            await session.execute(
                select(Paper, DatasetVersionItem.rank)
                .select_from(DatasetVersionItem)
                .join(Paper, Paper.id == DatasetVersionItem.paper_id)
                .where(DatasetVersionItem.version_id == version_id, match_clause)
                .order_by(
                    func.coalesce(func.ts_rank_cd(Paper.tsv, tsq), 0.0).desc(),
                    DatasetVersionItem.rank.asc(),
                )
                .limit(safe_limit)
            )
        ).all()
    else:
        rows = (
            await session.execute(
                select(Paper, QueryResult.rank)
                .select_from(QueryResult)
                .join(Paper, Paper.id == QueryResult.paper_id)
                .where(QueryResult.query_id == query_id, QueryResult.in_dataset.is_(True), match_clause)
                .order_by(
                    func.coalesce(func.ts_rank_cd(Paper.tsv, tsq), 0.0).desc(),
                    func.coalesce(QueryResult.rank, 1_000_000).asc(),
                )
                .limit(safe_limit)
            )
        ).all()
    return [
        {
            "id": str(paper.id),
            "title": paper.title,
            "abstract": (paper.abstract[:500] + "...")
            if paper.abstract and len(paper.abstract) > 500
            else paper.abstract,
            "doi": paper.doi,
            "arxiv_id": paper.arxiv_id,
            "venue": paper.venue,
            "year": paper.first_published.year if paper.first_published else None,
            "citation_count": paper.citation_count,
            "rank": rank_val,
        }
        for paper, rank_val in rows
    ]


async def get_papers(
    session: AsyncSession,
    query_id: UUID,
    paper_ids: Sequence[UUID | str] = (),
    *,
    version_num: int | None = None,
) -> list[dict[str, Any]]:
    """Retrieve full metadata for specific paper UUIDs belonging to the query's dataset."""
    parsed_ids: list[UUID] = []
    for raw_id in paper_ids:
        if isinstance(raw_id, UUID):
            parsed_ids.append(raw_id)
        elif isinstance(raw_id, str):
            try:
                parsed_ids.append(UUID(raw_id.strip()))
            except ValueError:
                continue

    if not parsed_ids:
        return []

    version_id = await _resolve_version_id(session, query_id, version_num)
    if version_id is not None:
        rows: Sequence[Any] = (
            await session.execute(
                select(Paper, DatasetVersionItem.rank)
                .select_from(DatasetVersionItem)
                .join(Paper, Paper.id == DatasetVersionItem.paper_id)
                .where(DatasetVersionItem.version_id == version_id, Paper.id.in_(parsed_ids[:50]))
                .order_by(DatasetVersionItem.rank.asc())
            )
        ).all()
    else:
        rows = (
            await session.execute(
                select(Paper, QueryResult.rank)
                .select_from(QueryResult)
                .join(Paper, Paper.id == QueryResult.paper_id)
                .where(
                    QueryResult.query_id == query_id,
                    QueryResult.in_dataset.is_(True),
                    Paper.id.in_(parsed_ids[:50]),
                )
                .order_by(func.coalesce(QueryResult.rank, 1_000_000).asc())
            )
        ).all()
    if not rows:
        return []

    found_ids = [paper.id for paper, _ in rows]
    authors_by_paper: dict[UUID, list[str]] = defaultdict(list)
    author_rows = (
        await session.execute(
            select(PaperAuthor.paper_id, Author.display_name)
            .join(Author, Author.id == PaperAuthor.author_id)
            .where(PaperAuthor.paper_id.in_(found_ids))
            .order_by(PaperAuthor.paper_id, PaperAuthor.position.asc())
        )
    ).all()
    for pid, display_name in author_rows:
        authors_by_paper[pid].append(display_name)

    return [
        {
            "id": str(paper.id),
            "title": paper.title,
            "abstract": paper.abstract,
            "authors": authors_by_paper.get(paper.id, []),
            "doi": paper.doi,
            "arxiv_id": paper.arxiv_id,
            "venue": paper.venue,
            "first_published": paper.first_published.isoformat() if paper.first_published else None,
            "citation_count": paper.citation_count,
            "rank": rank_val,
        }
        for paper, rank_val in rows
    ]


async def topic_clusters(
    session: AsyncSession,
    query_id: UUID,
    k: int = 6,
    *,
    seed: int = 42,
    version_num: int | None = None,
) -> list[dict[str, Any]]:
    """Cluster dataset embeddings with pure-numpy k-means++ and return representative papers & growth trends."""
    safe_k = max(1, min(int(k), 25))
    version_id = await _resolve_version_id(session, query_id, version_num)

    if version_id is not None:
        stmt = (
            select(
                Paper.id,
                Paper.title,
                Paper.doi,
                Paper.first_published,
                Paper.embedding,
            )
            .select_from(DatasetVersionItem)
            .join(Paper, Paper.id == DatasetVersionItem.paper_id)
            .where(DatasetVersionItem.version_id == version_id, Paper.embedding.is_not(None))
            .order_by(DatasetVersionItem.rank.asc(), Paper.id.asc())
        )
    else:
        stmt = (
            select(
                Paper.id,
                Paper.title,
                Paper.doi,
                Paper.first_published,
                Paper.embedding,
            )
            .select_from(QueryResult)
            .join(Paper, Paper.id == QueryResult.paper_id)
            .where(
                QueryResult.query_id == query_id,
                QueryResult.in_dataset.is_(True),
                Paper.embedding.is_not(None),
            )
            .order_by(func.coalesce(QueryResult.rank, 1_000_000).asc(), Paper.id.asc())
        )

    rows = (await session.execute(stmt)).all()
    items: list[dict[str, Any]] = []
    for pid, title, doi, first_pub, emb in rows:
        vec = emb.to_list() if hasattr(emb, "to_list") else list(emb)
        items.append(
            {
                "id": str(pid),
                "title": title,
                "doi": doi,
                "first_published": first_pub,
                "embedding": vec,
            }
        )
    return build_topic_clusters_from_items(items, k=safe_k, seed=seed)


async def compute_dataset_stats(
    session: AsyncSession,
    query_id: UUID,
    *,
    version_num: int | None = None,
    k_clusters: int = 6,
) -> dict[str, Any]:
    """Compute pre-built SQL statistics and pure-numpy embedding topic clusters for a query dataset."""
    by_year = await count_by_year(session, query_id, version_num=version_num)
    venues = await top_venues(session, query_id, limit=10, version_num=version_num)
    authors = await top_authors(session, query_id, limit=10, version_num=version_num)
    sources = await source_distribution(session, query_id, version_num=version_num)
    cited = await top_cited_papers(session, query_id, limit=10, version_num=version_num)
    clusters = await topic_clusters(session, query_id, k=k_clusters, version_num=version_num)

    cluster_total = sum(int(c.get("size", 0)) for c in clusters)
    year_total = sum(int(y.get("count", 0)) for y in by_year)
    total_papers = max(cluster_total, year_total)

    return {
        "query_id": str(query_id),
        "version_num": version_num,
        "total_papers": total_papers,
        "by_year": by_year,
        "top_venues": venues,
        "top_authors": authors,
        "sources": sources,
        "top_cited_papers": cited,
        "topic_clusters": clusters,
    }


def get_stats_tool_definitions() -> list[dict[str, Any]]:
    """Return OpenAI/LiteLLM function-calling schemas for all 8 safe parameterized dataset tools."""
    return [
        {
            "type": "function",
            "function": {
                "name": "count_by_year",
                "description": "Count papers in the current query dataset grouped by publication year.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "year_from": {
                            "type": "integer",
                            "description": "Optional inclusive lower bound publication year.",
                        },
                        "year_to": {
                            "type": "integer",
                            "description": "Optional inclusive upper bound publication year.",
                        },
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "top_venues",
                "description": "List the top journals and conferences by paper count in the dataset.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "limit": {
                            "type": "integer",
                            "description": "Maximum number of venues to return (1-100, default 10).",
                        },
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "top_authors",
                "description": "List the most frequent authors in the dataset by paper count.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "limit": {
                            "type": "integer",
                            "description": "Maximum number of authors to return (1-100, default 10).",
                        },
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "source_distribution",
                "description": "Return paper counts contributed by each scholarly source (arxiv, openalex, etc.).",
                "parameters": {
                    "type": "object",
                    "properties": {},
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "top_cited_papers",
                "description": "Return the highest-citation papers within the dataset.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "limit": {
                            "type": "integer",
                            "description": "Maximum number of papers to return (1-50, default 10).",
                        },
                    },
                    "required": [],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "search_within",
                "description": "Run an exact full-text keyword search strictly inside the current dataset.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "text_query": {
                            "type": "string",
                            "description": "Keywords or phrase to search within titles and abstracts.",
                        },
                        "limit": {
                            "type": "integer",
                            "description": "Maximum matching papers to return (1-50, default 10).",
                        },
                    },
                    "required": ["text_query"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "get_papers",
                "description": "Fetch full metadata and abstracts for specific paper UUIDs in the dataset.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "paper_ids": {
                            "type": "array",
                            "items": {"type": "string"},
                            "description": "List of paper UUID strings from the dataset.",
                        },
                    },
                    "required": ["paper_ids"],
                },
            },
        },
        {
            "type": "function",
            "function": {
                "name": "topic_clusters",
                "description": (
                    "Cluster all dataset paper embeddings via k-means into k research sub-topics "
                    "with share %, recent growth trend, and top 5 representative papers."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "k": {
                            "type": "integer",
                            "description": "Number of topic clusters (1-25, default 6).",
                        },
                    },
                    "required": [],
                },
            },
        },
    ]


async def execute_stats_tool(
    session: AsyncSession,
    query_id: UUID,
    tool_name: str,
    arguments: Mapping[str, Any] | None = None,
    *,
    version_num: int | None = None,
) -> Any:
    """Safely dispatch a tool-calling request to the bound dataset tool function."""
    args = dict(arguments or {})
    mod = sys.modules[__name__]

    if tool_name == "count_by_year":
        fn = mod.count_by_year
        return await fn(
            session,
            query_id,
            year_from=args.get("year_from"),
            year_to=args.get("year_to"),
            version_num=version_num,
        )
    if tool_name == "top_venues":
        fn = mod.top_venues
        return await fn(
            session,
            query_id,
            limit=int(args.get("limit", args.get("n", 10))),
            version_num=version_num,
        )
    if tool_name == "top_authors":
        fn = mod.top_authors
        return await fn(
            session,
            query_id,
            limit=int(args.get("limit", args.get("n", 10))),
            version_num=version_num,
        )
    if tool_name == "source_distribution":
        fn = mod.source_distribution
        return await fn(session, query_id, version_num=version_num)
    if tool_name == "top_cited_papers":
        fn = mod.top_cited_papers
        return await fn(
            session,
            query_id,
            limit=int(args.get("limit", args.get("n", 10))),
            version_num=version_num,
        )
    if tool_name == "search_within":
        fn = mod.search_within
        text_q = str(args.get("text_query", args.get("text", args.get("query", ""))))
        return await fn(
            session,
            query_id,
            text_query=text_q,
            limit=int(args.get("limit", args.get("k", 10))),
            version_num=version_num,
        )
    if tool_name == "get_papers":
        fn = mod.get_papers
        raw_ids = args.get("paper_ids", args.get("ids", []))
        ids_seq = raw_ids if isinstance(raw_ids, list) else []
        return await fn(session, query_id, paper_ids=ids_seq, version_num=version_num)
    if tool_name == "topic_clusters":
        fn = mod.topic_clusters
        return await fn(
            session,
            query_id,
            k=int(args.get("k", 6)),
            version_num=version_num,
        )

    return {"error": f"Unknown tool: {tool_name}"}
