"""Integration tests for T-002: Postgres + pgvector extension and Alembic migrated schema."""

from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine

from arxivlm.core.config import Settings
import arxivlm.db.session as db_session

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


@pytest.mark.integration
@pytest.mark.asyncio
async def test_pgvector_extension_and_migrated_tables() -> None:
    """Connect to Postgres via Settings().database_url and verify pgvector + all domain tables."""
    settings = Settings()
    assert settings.database_url.startswith("postgresql")
    assert db_session is not None

    engine = create_async_engine(settings.database_url)
    try:
        async with engine.connect() as conn:
            ext_row = await conn.execute(
                text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
            )
            assert ext_row.scalar_one_or_none() == "vector", (
                "pgvector extension 'vector' is not installed in database"
            )

            tables_result = await conn.execute(
                text(
                    "SELECT table_name FROM information_schema.tables "
                    "WHERE table_schema = 'public'"
                )
            )
            existing_tables = {row[0] for row in tables_result.fetchall()}
    finally:
        await engine.dispose()

    missing_tables = EXPECTED_TABLES - existing_tables
    assert not missing_tables, f"Missing expected migrated tables: {sorted(missing_tables)}"
