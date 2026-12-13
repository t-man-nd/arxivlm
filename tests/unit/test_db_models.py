"""Spec tests for T-001: SQLAlchemy 2 ORM models, pgvector HALFVEC(384), and initial Alembic migration."""

from __future__ import annotations

from pathlib import Path

from pgvector.sqlalchemy import HALFVEC
from sqlalchemy import Table, UniqueConstraint

EXPECTED_TABLES = {
    "papers",
    "authors",
    "paper_authors",
    "queries",
    "query_results",
    "crawl_jobs",
    "dataset_versions",
    "dataset_version_items",
    "query_watches",
    "watch_runs",
    "llm_usage",
}


def _has_single_column_unique(table: Table, col_name: str) -> bool:
    col = table.c[col_name]
    if col.unique:
        return True
    for constraint in table.constraints:
        if isinstance(constraint, UniqueConstraint):
            cols = [c.name for c in constraint.columns]
            if cols == [col_name]:
                return True
    for index in table.indexes:
        if index.unique and [c.name for c in index.columns] == [col_name]:
            return True
    return False


def test_orm_models_and_metadata_tables() -> None:
    from arxivlm.db.models import (
        Author,
        Base,
        CrawlJob,
        DatasetVersion,
        DatasetVersionItem,
        LLMUsage,
        Paper,
        PaperAuthor,
        Query,
        QueryResult,
        QueryWatch,
        WatchRun,
    )

    model_classes = (
        Paper,
        Author,
        PaperAuthor,
        Query,
        QueryResult,
        CrawlJob,
        DatasetVersion,
        DatasetVersionItem,
        QueryWatch,
        WatchRun,
        LLMUsage,
    )
    for cls in model_classes:
        assert issubclass(cls, Base), f"{cls.__name__} must inherit from Base"

    tables = Base.metadata.tables
    assert EXPECTED_TABLES <= set(tables.keys())


def test_papers_table_columns_and_halfvec() -> None:
    from arxivlm.db.models import Base

    papers = Base.metadata.tables["papers"]
    expected_cols = {
        "id",
        "doi",
        "arxiv_id",
        "pmid",
        "openalex_id",
        "s2_id",
        "title",
        "abstract",
        "first_published",
        "date_source",
        "venue",
        "citation_count",
        "sources",
        "title_hash",
        "content_hash",
        "tsv",
        "embedding",
    }
    assert expected_cols <= set(papers.c.keys())

    emb_type = papers.c.embedding.type
    assert isinstance(emb_type, HALFVEC), f"Expected HALFVEC, got {type(emb_type)}"
    assert emb_type.dim == 384

    assert papers.c.tsv.computed is not None, "papers.tsv must be a GENERATED ALWAYS STORED column"

    for unique_col in ("doi", "arxiv_id", "pmid"):
        assert _has_single_column_unique(papers, unique_col), f"papers.{unique_col} must be UNIQUE"


def test_query_results_s2_and_s3_columns() -> None:
    from arxivlm.db.models import Base

    tables = Base.metadata.tables

    qr = tables["query_results"]
    assert {"query_id", "paper_id", "rrf_score", "cosine", "rerank_score", "rank", "in_dataset"} <= set(qr.c.keys())

    dv = tables["dataset_versions"]
    assert {"id", "query_id", "version_num", "paper_count", "sha256_manifest", "created_at"} <= set(dv.c.keys())

    dvi = tables["dataset_version_items"]
    assert {"version_id", "paper_id", "rank", "rrf_score", "cosine"} <= set(dvi.c.keys())

    qw = tables["query_watches"]
    assert {"id", "query_id", "interval_hours", "enabled", "last_run_at", "next_run_at"} <= set(qw.c.keys())

    wr = tables["watch_runs"]
    assert {"id", "watch_id", "version_id", "new_papers_count", "ran_at"} <= set(wr.c.keys())

    usage = tables["llm_usage"]
    assert {
        "query_id",
        "operation",
        "model",
        "prompt_tokens",
        "completion_tokens",
        "cached_tokens",
        "cost_usd",
        "latency_ms",
        "created_at",
    } <= set(usage.c.keys())


def test_db_session_module_importable() -> None:
    import arxivlm.db.session as db_session

    assert db_session is not None


def test_alembic_initial_migration_ddl(repo_root: Path) -> None:
    alembic_ini = repo_root / "alembic.ini"
    env_py = repo_root / "migrations" / "env.py"
    versions_dir = repo_root / "migrations" / "versions"

    assert alembic_ini.is_file(), "alembic.ini must exist at repository root"
    assert env_py.is_file(), "migrations/env.py must exist"
    assert versions_dir.is_dir(), "migrations/versions/ directory must exist"

    migration_files = sorted(p for p in versions_dir.glob("*.py") if p.name != "__init__.py")
    assert migration_files, "At least one Alembic migration must exist under migrations/versions/"

    combined_sql = "\n".join(p.read_text(encoding="utf-8") for p in migration_files)
    assert "CREATE EXTENSION IF NOT EXISTS vector" in combined_sql
    assert "halfvec_cosine_ops" in combined_sql
    assert "SET COMPRESSION lz4" in combined_sql
    assert "gin" in combined_sql.lower()
    assert "def upgrade(" in combined_sql
    assert "def downgrade(" in combined_sql


async def test_db_session_lifecycle_without_network() -> None:
    from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

    from arxivlm.core.config import Settings
    from arxivlm.db.session import (
        create_engine,
        dispose_engine,
        get_db_session,
        get_engine,
        get_session_factory,
    )

    await dispose_engine()

    custom_engine = create_engine(Settings(_env_file=None))
    assert isinstance(custom_engine, AsyncEngine)
    assert custom_engine.url.drivername == "postgresql+asyncpg"
    await custom_engine.dispose()

    singleton_1 = get_engine()
    singleton_2 = get_engine()
    assert singleton_1 is singleton_2

    factory = get_session_factory()
    assert get_session_factory() is factory

    gen = get_db_session()
    session = await anext(gen)
    assert isinstance(session, AsyncSession)
    await gen.aclose()

    await dispose_engine()
    singleton_3 = get_engine()
    assert singleton_3 is not singleton_1
    await dispose_engine()
