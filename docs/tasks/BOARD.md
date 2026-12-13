# BOARD (active milestone: M0 → M6)

| ID | Title | Owner | Status | Branch |
|----|-------|-------|--------|--------|
| T-001 | M0 Scaffold Python package, DB models & Alembic | coder | Done | t-001-scaffold |
| T-002 | M0 Infra Compose pgvector, shared HTTP client & A4 real fixtures | network-admin | Done | t-002-infra-http |
| T-003 | M1/M3 Normalize, Dedup/Merge & 5 Source Adapters | coder | SpecTests | t-003-sources-dedup |
| T-004 | M2/S2 FastEmbed halfvec(384), Hybrid Search RRF/Exact & Versioning/Watch | coder | SpecTests | t-004-search-versioning |
| T-005 | M3/M4/S3 Streaming Crawler, Procrastinate Worker, Planner & Budget Guard | coder | SpecTests | t-005-crawler-planner-budget |
| T-006 | M5/M6 Polars Export, SQL Stats/Clusters, RAG Answer, FastAPI + SSE + HTMX UI | coder | SpecTests | t-006-api-rag-ui |
| T-007 | S1 Recall Benchmark Suite (~20 queries) & Regression Gate | coder | Todo | t-007-recall-benchmark |

## Blocked
- *(Note)* Live Gemini API calls require `GEMINI_API_KEY` in `.env` before live LLM execution (planner & `/ask` also support deterministic fallback / LiteLLM configurable provider; unit & integration tests mock LiteLLM).

## Decisions log
- 2026-12-13: D1 Gemini (Flash planner, Pro answer) via LiteLLM · D2 single-user (`127.0.0.1`, no auth) · D3 max 10 000 papers/query.
- 2026-12-13: S1 Recall benchmark gate · S2 Watch queries + immutable `dataset_versions` · S3 Gemini token/USD guardrails (`llm_usage`).
- 2026-12-13: A1 `scripts/check_scope.py` + pre-commit hook · A2 Test-First TDD by `tester` · A3 `scripts/worktree.py` · A4 `scripts/record_fixtures.py`.
