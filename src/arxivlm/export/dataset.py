"""Polars tabular dataset exporter (Parquet zstd, CSV, JSONL) and TTL cleanup (M5, S2)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal
from uuid import UUID

import polars as pl
from sqlalchemy.ext.asyncio import AsyncSession

from arxivlm.core.config import Settings, get_settings
from arxivlm.core.logging import get_logger
from arxivlm.core.schemas import PaperOut
from arxivlm.export.versioning import get_version_papers

logger = get_logger(__name__)

ExportFormat = Literal["parquet", "csv", "jsonl"]

_SUPPORTED_EXPORT_SUFFIXES = frozenset({".parquet", ".csv", ".jsonl"})


def _build_export_dataframe(
    papers: Sequence[PaperOut],
    *,
    flatten_lists: bool,
) -> pl.DataFrame:
    """Convert ranked ``PaperOut`` items into a strongly-typed Polars DataFrame."""
    list_dtype: Any = pl.String if flatten_lists else pl.List(pl.String)
    schema: dict[str, Any] = {
        "id": pl.String,
        "rank": pl.Int64,
        "title": pl.String,
        "abstract": pl.String,
        "first_published": pl.String,
        "date_source": pl.String,
        "authors": list_dtype,
        "doi": pl.String,
        "arxiv_id": pl.String,
        "pmid": pl.String,
        "openalex_id": pl.String,
        "s2_id": pl.String,
        "venue": pl.String,
        "citation_count": pl.Int64,
        "sources": list_dtype,
        "rrf_score": pl.Float64,
        "cosine": pl.Float64,
        "rerank_score": pl.Float64,
    }

    if not papers:
        return pl.DataFrame(schema=schema)

    rows: list[dict[str, Any]] = []
    for idx, paper in enumerate(papers, start=1):
        authors_val: str | list[str] = "; ".join(paper.authors) if flatten_lists else list(paper.authors)
        sources_val: str | list[str] = "; ".join(paper.sources) if flatten_lists else list(paper.sources)
        rows.append(
            {
                "id": str(paper.id),
                "rank": paper.rank if paper.rank is not None else idx,
                "title": paper.title,
                "abstract": paper.abstract,
                "first_published": paper.first_published.isoformat() if paper.first_published is not None else None,
                "date_source": paper.date_source,
                "authors": authors_val,
                "doi": paper.doi,
                "arxiv_id": paper.arxiv_id,
                "pmid": paper.pmid,
                "openalex_id": paper.openalex_id,
                "s2_id": paper.s2_id,
                "venue": paper.venue,
                "citation_count": paper.citation_count,
                "sources": sources_val,
                "rrf_score": paper.rrf_score,
                "cosine": paper.cosine,
                "rerank_score": paper.rerank_score,
            }
        )

    return pl.DataFrame(rows, schema=schema)


def write_papers_export(
    papers: Sequence[PaperOut],
    *,
    out_dir: Path | str,
    stem: str,
    fmt: ExportFormat = "parquet",
) -> Path:
    """Write ``papers`` to ``{out_dir}/{stem}.{fmt}`` using Polars (Parquet uses zstd compression)."""
    if fmt not in ("parquet", "csv", "jsonl"):
        raise ValueError(f"Unsupported export format: {fmt!r}")

    target_dir = Path(out_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    safe_stem = Path(stem).name
    out_path = target_dir / f"{safe_stem}.{fmt}"

    df = _build_export_dataframe(papers, flatten_lists=(fmt == "csv"))
    if fmt == "parquet":
        df.write_parquet(out_path, compression="zstd")
    elif fmt == "csv":
        df.write_csv(out_path)
    else:
        df.write_ndjson(out_path)

    logger.info(
        "dataset_export_written",
        path=str(out_path),
        format=fmt,
        rows=df.height,
    )
    return out_path


def cleanup_expired_exports(
    export_dir: Path | str,
    *,
    ttl_hours: int = 72,
    now_ts: float | None = None,
) -> int:
    """Delete exported dataset files in ``export_dir`` older than ``ttl_hours``."""
    target_dir = Path(export_dir)
    if not target_dir.is_dir():
        return 0

    ref_now = float(now_ts) if now_ts is not None else time.time()
    cutoff = ref_now - float(ttl_hours) * 3600.0
    deleted = 0

    for entry in target_dir.iterdir():
        if not entry.is_file() or entry.name.startswith("."):
            continue
        try:
            if entry.stat().st_mtime < cutoff:
                entry.unlink(missing_ok=True)
                deleted += 1
        except OSError:
            continue

    if deleted > 0:
        logger.info("dataset_exports_cleaned", export_dir=str(target_dir), deleted=deleted, ttl_hours=ttl_hours)
    return deleted


async def export_query_dataset(
    session: AsyncSession,
    query_id: UUID,
    *,
    fmt: ExportFormat = "parquet",
    version_num: int | None = None,
    settings: Settings | None = None,
) -> Path:
    """Export a query's latest or version-pinned (S2) dataset snapshot to disk and run TTL cleanup."""
    cfg = settings if settings is not None else get_settings()
    out_dir = Path(cfg.export_dir)
    cleanup_expired_exports(out_dir, ttl_hours=cfg.export_ttl_hours)

    papers = await get_version_papers(session, query_id, version_num)
    version_label = f"v{version_num}" if version_num is not None else "latest"
    stem = f"dataset_{query_id}_{version_label}"
    return write_papers_export(papers, out_dir=out_dir, stem=stem, fmt=fmt)
