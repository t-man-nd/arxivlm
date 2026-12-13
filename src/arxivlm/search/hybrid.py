"""Two-mode hybrid retrieval: HNSW+FTS candidate discovery and exact cosine + RRF dataset ranking."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import date
from uuid import UUID

from sqlalchemy import text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from arxivlm.core.config import get_settings
from arxivlm.core.logging import get_logger
from arxivlm.core.schemas import QueryPlan
from arxivlm.db.models import QueryResult
from arxivlm.pipeline.embed import format_paper_text
from arxivlm.search.rerank import Reranker, build_reranker

logger = get_logger(__name__)

_WORD_RE = re.compile(r"[A-Za-z0-9]+")
_KW_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "between",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "it",
        "of",
        "on",
        "or",
        "that",
        "the",
        "this",
        "to",
        "with",
    }
)

_DISCOVER_LEX_SQL = text(
    """
    SELECT p.id
    FROM papers p,
         websearch_to_tsquery('english', :kw_filter) q_filter,
         websearch_to_tsquery('english', :kw_rank) q_rank
    WHERE numnode(q_filter) > 0
      AND p.tsv @@ q_filter
      AND (CAST(:date_from AS date) IS NULL OR p.first_published >= CAST(:date_from AS date))
      AND (CAST(:date_to AS date) IS NULL OR p.first_published <= CAST(:date_to AS date))
    ORDER BY ts_rank_cd(p.tsv, CASE WHEN numnode(q_rank) > 0 THEN q_rank ELSE q_filter END) DESC,
             p.id ASC
    LIMIT :lim
    """
)

_DISCOVER_SEM_SQL = text(
    """
    SELECT p.id
    FROM papers p
    WHERE p.embedding IS NOT NULL
      AND (CAST(:date_from AS date) IS NULL OR p.first_published >= CAST(:date_from AS date))
      AND (CAST(:date_to AS date) IS NULL OR p.first_published <= CAST(:date_to AS date))
    ORDER BY p.embedding <=> CAST(:qvec AS halfvec(384)) ASC,
             p.id ASC
    LIMIT :lim
    """
)

_EXACT_RRF_SQL = text(
    """
    WITH c AS MATERIALIZED (
        SELECT p.id, p.title, p.abstract, p.tsv, p.embedding
        FROM query_results qr
        JOIN papers p ON p.id = qr.paper_id
        WHERE qr.query_id = :qid
          AND (CAST(:date_from AS date) IS NULL OR p.first_published >= CAST(:date_from AS date))
          AND (CAST(:date_to AS date) IS NULL OR p.first_published <= CAST(:date_to AS date))
    ),
    lex AS (
        SELECT c.id,
               row_number() OVER (
                   ORDER BY ts_rank_cd(
                       c.tsv,
                       CASE WHEN numnode(q_rank) > 0 THEN q_rank ELSE q_filter END
                   ) DESC,
                   c.id ASC
               ) AS r
        FROM c,
             websearch_to_tsquery('english', :kw_filter) q_filter,
             websearch_to_tsquery('english', :kw_rank) q_rank
        WHERE :has_kw
          AND numnode(q_filter) > 0
          AND c.tsv @@ q_filter
    ),
    sem AS (
        SELECT c.id,
               (1.0 - (c.embedding <=> CAST(:qvec AS halfvec(384))))::float8 AS cos,
               row_number() OVER (
                   ORDER BY (c.embedding <=> CAST(:qvec AS halfvec(384))) ASC,
                            c.id ASC
               ) AS r
        FROM c
        WHERE c.embedding IS NOT NULL
    )
    SELECT c.id,
           c.title,
           c.abstract,
           sem.cos,
           (
               COALESCE(1.0 / (:rrf_k + lex.r), 0.0) +
               COALESCE(1.0 / (:rrf_k + sem.r), 0.0)
           )::float8 AS rrf
    FROM c
    LEFT JOIN sem ON sem.id = c.id
    LEFT JOIN lex ON lex.id = c.id
    WHERE (sem.cos IS NOT NULL AND sem.cos >= :tau) OR lex.r IS NOT NULL
    ORDER BY rrf DESC, sem.cos DESC NULLS LAST, c.id ASC
    LIMIT :max_papers
    """
)

_UPDATE_RANKED_SQL = text(
    """
    UPDATE query_results
    SET rrf_score = :rrf_score,
        cosine = :cosine,
        rerank_score = :rerank_score,
        rank = :rank,
        in_dataset = true
    WHERE query_id = :query_id AND paper_id = :paper_id
    """
)


def _format_halfvec(vec: Sequence[float]) -> str:
    return "[" + ",".join(str(float(v)) for v in vec) + "]"


def _extract_words(phrases: Sequence[str]) -> list[str]:
    seen: set[str] = set()
    ordered: list[str] = []
    for phrase in phrases:
        for word in _WORD_RE.findall(phrase):
            low = word.lower()
            if low not in seen:
                seen.add(low)
                ordered.append(word)
    return ordered


def _build_tsquery_strings(plan: QueryPlan) -> tuple[str, str]:
    """Construct ``(kw_filter, kw_rank)`` strings for PostgreSQL ``websearch_to_tsquery``."""
    must_words = _extract_words(plan.keywords.must)
    should_words = _extract_words(plan.keywords.should)
    exclude_words = _extract_words(plan.keywords.exclude)
    excl_clause = " ".join(f"-{w}" for w in exclude_words)

    if must_words:
        kw_filter = " ".join(must_words)
        if excl_clause:
            kw_filter = f"{kw_filter} {excl_clause}"
        rank_words = _extract_words([*plan.keywords.must, *plan.keywords.should])
        kw_rank = " OR ".join(rank_words) if rank_words else " ".join(must_words)
        return kw_filter, kw_rank

    if should_words:
        or_clause = " OR ".join(should_words)
        kw_filter = f"{or_clause} {excl_clause}".strip()
        return kw_filter, or_clause

    fallback_source = plan.semantic_query.strip() or plan.intent.strip()
    fallback_words = [w for w in _extract_words([fallback_source]) if len(w) >= 2 and w.lower() not in _KW_STOPWORDS]
    if not fallback_words:
        return "", ""
    or_fallback = " OR ".join(fallback_words)
    kw_filter = f"{or_fallback} {excl_clause}".strip()
    return kw_filter, or_fallback


def _resolve_date_bounds(plan: QueryPlan) -> tuple[date | None, date | None]:
    date_from = date(plan.filters.year_from, 1, 1) if plan.filters.year_from is not None else None
    date_to = date(plan.filters.year_to, 12, 31) if plan.filters.year_to is not None else None
    return date_from, date_to


async def _configure_hnsw_session(session: AsyncSession) -> None:
    """Enable high-recall HNSW scanning GUCs inside savepoints so unsupported GUCs never abort transactions."""
    for guc_sql in (
        "SET LOCAL hnsw.ef_search = 1000",
        "SET LOCAL hnsw.iterative_scan = 'relaxed_order'",
    ):
        try:
            async with session.begin_nested():
                await session.execute(text(guc_sql))
        except DBAPIError:
            logger.debug("hnsw_guc_unsupported", sql=guc_sql)


async def discover_local_candidates(
    session: AsyncSession,
    query_id: UUID,
    plan: QueryPlan,
    query_vec: Sequence[float],
    limit: int = 2000,
) -> int:
    """Discover local candidate papers via Postgres FTS + pgvector HNSW and link them in ``query_results``."""
    if limit <= 0:
        return 0

    await _configure_hnsw_session(session)
    kw_filter, kw_rank = _build_tsquery_strings(plan)
    date_from, date_to = _resolve_date_bounds(plan)
    qvec_str = _format_halfvec(query_vec)

    lex_ids: list[UUID] = []
    if kw_filter:
        lex_rows = await session.execute(
            _DISCOVER_LEX_SQL,
            {
                "kw_filter": kw_filter,
                "kw_rank": kw_rank or kw_filter,
                "date_from": date_from,
                "date_to": date_to,
                "lim": limit,
            },
        )
        lex_ids = [row[0] for row in lex_rows.all()]

    sem_rows = await session.execute(
        _DISCOVER_SEM_SQL,
        {
            "qvec": qvec_str,
            "date_from": date_from,
            "date_to": date_to,
            "lim": limit,
        },
    )
    sem_ids: list[UUID] = [row[0] for row in sem_rows.all()]

    # Interleave lexical and semantic discoveries by rank, capped at `limit`
    candidate_ids: list[UUID] = []
    seen: set[UUID] = set()
    max_len = max(len(lex_ids), len(sem_ids))
    for idx in range(max_len):
        if idx < len(lex_ids) and lex_ids[idx] not in seen:
            seen.add(lex_ids[idx])
            candidate_ids.append(lex_ids[idx])
            if len(candidate_ids) >= limit:
                break
        if idx < len(sem_ids) and sem_ids[idx] not in seen:
            seen.add(sem_ids[idx])
            candidate_ids.append(sem_ids[idx])
            if len(candidate_ids) >= limit:
                break

    if candidate_ids:
        values = [{"query_id": query_id, "paper_id": pid} for pid in candidate_ids]
        stmt = pg_insert(QueryResult).values(values).on_conflict_do_nothing(index_elements=["query_id", "paper_id"])
        await session.execute(stmt)
        await session.flush()

    logger.info(
        "local_candidates_discovered",
        query_id=str(query_id),
        lex_count=len(lex_ids),
        sem_count=len(sem_ids),
        discovered_count=len(candidate_ids),
    )
    return len(candidate_ids)


async def rank_query_dataset(
    session: AsyncSession,
    query_id: UUID,
    plan: QueryPlan,
    query_vec: Sequence[float],
    tau: float = 0.25,
    reranker: Reranker | None = None,
) -> int:
    """Compute exact cosine + lexical RRF (k=60) over query candidates, cap at D3 <= 10,000, and optionally rerank."""
    cfg = get_settings()
    effective_max = min(plan.max_papers, cfg.max_papers, 10000)
    kw_filter, kw_rank = _build_tsquery_strings(plan)
    date_from, date_to = _resolve_date_bounds(plan)
    qvec_str = _format_halfvec(query_vec)

    rows = (
        await session.execute(
            _EXACT_RRF_SQL,
            {
                "qid": query_id,
                "date_from": date_from,
                "date_to": date_to,
                "kw_filter": kw_filter,
                "kw_rank": kw_rank or kw_filter,
                "has_kw": bool(kw_filter),
                "qvec": qvec_str,
                "rrf_k": float(cfg.rrf_k),
                "tau": float(tau),
                "max_papers": effective_max,
            },
        )
    ).all()

    # Reset all candidate rows for this query before applying new deterministic ranking
    await session.execute(
        update(QueryResult)
        .where(QueryResult.query_id == query_id)
        .values(
            in_dataset=False,
            rank=None,
            rrf_score=None,
            cosine=None,
            rerank_score=None,
        )
    )

    if not rows:
        await session.flush()
        return 0

    active_reranker = reranker if reranker is not None else build_reranker(cfg)
    top_k = min(cfg.reranker_top_k, len(rows))
    top_items: list[tuple[UUID, str]] = [(row[0], format_paper_text(row[1], row[2])) for row in rows[:top_k]]
    rerank_query = plan.semantic_query.strip() or plan.intent.strip()
    rerank_scores = active_reranker.rerank(rerank_query, top_items, top_n=top_k)

    update_params = [
        {
            "query_id": query_id,
            "paper_id": row[0],
            "cosine": float(row[3]) if row[3] is not None else None,
            "rrf_score": float(row[4]),
            "rerank_score": float(rerank_scores[row[0]]) if row[0] in rerank_scores else None,
            "rank": rank_idx,
        }
        for rank_idx, row in enumerate(rows, start=1)
    ]
    await session.execute(_UPDATE_RANKED_SQL, update_params)
    await session.flush()

    logger.info(
        "query_dataset_ranked",
        query_id=str(query_id),
        in_dataset_count=len(rows),
        reranked_count=len(rerank_scores),
    )
    return len(rows)
