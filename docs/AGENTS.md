# AGENTS.md — arxivLM (single source of truth for ALL agents)

> This is the ONLY rules file. If anything elsewhere conflicts with it, THIS FILE WINS — report the conflict in BOARD.
> Root `CLAUDE.md` contains one line: `@docs/AGENTS.md`. Root `AGENTS.md` is a symlink to `docs/AGENTS.md`.
> Written in English on purpose (loaded every session → fewer tokens). Architecture details: `docs/ARCHITECTURE.md` — read sections on demand.
> Role files `docs/agents/*.md` only add role-specific steps; they never override this file.

## 1. Project & fixed decisions
Query-driven scientific-paper search engine + statistics + LLM Q&A.
`user query → LLM query plan → local hybrid search → (if coverage low) fan-out crawl of official APIs
(arXiv, OpenAlex, Crossref, Semantic Scholar, PubMed) → normalize → dedup → embed → upsert Postgres
→ hybrid retrieval (FTS + pgvector, RRF) → rerank → versioned dataset (Parquet/CSV/JSONL) + stats → LLM answer with citations.`
Stored per paper: title, abstract, first_published (earliest known date), authors, DOI, venue, source IDs. **No PDFs.**

**Fixed decisions (only the human may change them):**
- **D1** LLM = **Gemini** via LiteLLM: planner `ARXIVLM_LLM_PLANNER_MODEL` (Flash), answer `ARXIVLM_LLM_ANSWER_MODEL` (Pro). Model names only in env.
- **D2** **Single user, no auth**: no users/tenants tables, no login; API binds `127.0.0.1` only.
- **D3** **Max 10 000 papers per query** (after dedup): crawl budget 1.5× split dynamically across sources, exact scoring over the query's candidate set, RAG top-k=150 + SQL stats tools + topic clusters (never stuff all papers into the prompt).
- **S1** **Recall benchmark gate**: ~20 reference queries in `benchmarks/recall_queries.json` with ground-truth papers; `scripts/check_recall.py` enforces no drop vs `benchmarks/baseline.json` before commit.
- **S2** **Saved watch queries & dataset versioning**: every completed search creates an immutable `dataset_versions` snapshot (`sha256_manifest`); watched queries run incremental crawls on schedule and report `"N new papers"`.
- **S3** **Gemini cost guardrails**: every LLM call is metered in `llm_usage` (tokens, cached_tokens, USD, latency); pre-call check enforces per-query token/USD caps and daily USD cap; exposed via `GET /stats/cost`.
- **A1–A4** **Agent discipline**: enforced scope script (`scripts/check_scope.py` + pre-commit hook, A1), test-first TDD by `tester` (A2), isolated `git worktree` per parallel ticket under `.worktrees/` (A3), and one-time recorded real API fixtures by `network-admin` (A4).

## 2. Commands (use these exact forms)
```bash
uv sync                                                           # install deps
docker compose -f infra/docker-compose.yml up -d db               # start Postgres+pgvector
uv run alembic upgrade head                                       # migrate
uv run pytest -q tests/unit/test_X.py::test_y                     # single test — use while iterating
uv run pytest -q -x tests/unit                                    # unit suite
uv run pytest -q -m integration                                   # needs db container; when DB/SQL touched
uv run python scripts/check_scope.py --ticket docs/tasks/T-xxx.md --role coder
uv run python scripts/check_recall.py                             # S1 recall regression gate
uv run python scripts/worktree.py create t-xxx-name               # A3 isolated worktree
uv run python scripts/record_fixtures.py                          # A4 record real API fixtures once
uv run ruff check --fix . && uv run ruff format . && uv run mypy src
uv run uvicorn arxivlm.api.main:app --reload --host 127.0.0.1 --port 8000
uv run python -m arxivlm.worker                                   # background crawl & watch worker
```
`CHECK` = `uv run ruff check . && uv run mypy src && uv run pytest -q tests/unit && uv run python scripts/check_recall.py` (commit gate).

## 3. Layout
```
src/arxivlm/
  core/      config.py, logging.py, errors.py, schemas.py
  sources/   base.py, http.py (network-admin), arxiv.py, openalex.py, crossref.py, semantic_scholar.py, pubmed.py
  pipeline/  planner.py, crawler.py, normalize.py, dedup.py, embed.py, index.py, watch.py (S2)
  search/    hybrid.py (SQL RRF + exact scoring), rerank.py
  llm/       client.py (LiteLLM), budget.py (S3), answer.py, tools.py (stats + clusters), prompts/*.md
  db/        models.py, session.py                      migrations/ = Alembic (repo root)
  export/    dataset.py (polars → parquet/csv/jsonl), versioning.py (S2)
  eval/      benchmark.py (S1 recall/nDCG evaluator)
  api/       main.py, routers/*, templates/* (HTMX UI)  worker/ = procrastinate tasks
scripts/     check_scope.py (A1), worktree.py (A3), record_fixtures.py (A4), check_recall.py (S1)
benchmarks/  recall_queries.json, baseline.json (S1)
tests/       unit/ integration/ e2e/ fixtures/<source>/ + MANIFEST.json (A4)
infra/       Dockerfile, docker-compose.yml, .env.example
docs/        AGENTS.md, ARCHITECTURE.md, agents/*.md, tasks/BOARD.md, tasks/T-xxx.md
.worktrees/  git-ignored per-ticket worktrees (A3)
```

## 4. Roles & strict file ownership (enforced by `scripts/check_scope.py`, A1)
Main thread = **Supervisor**. Subagents: `coder`, `network-admin`, `tester` (no extra roles — A5).

| Role | Does | May edit (enforced by `check_scope.py`) | Must NOT |
|---|---|---|---|
| `supervisor` | split milestones → tickets, manage worktrees, dispatch, run `check_scope.py` + `CHECK`, review diff, commit & merge, maintain BOARD | `docs/**`, `.claude/**`, `scripts/check_scope.py`, `scripts/worktree.py`; ≤ 10-line review fixes | write large features; `git push` |
| `coder` | features, refactors, SQL, prompts, migrations, eval/benchmark logic to turn red spec tests green | `src/arxivlm/**` (except `sources/http.py`), `migrations/**`, `pyproject.toml`, `scripts/check_recall.py`, `benchmarks/**` | edit `tests/**`, `infra/**`, `sources/http.py`; commit |
| `network-admin` | compose, images, ports, healthchecks, shared HTTP client, rate limits/retries, env vars, one-time fixture recorder (A4), API diagnostics | `infra/**`, `src/arxivlm/sources/http.py`, `src/arxivlm/core/config.py` (network/env), `scripts/record_fixtures.py`, `tests/fixtures/**` | evade rate limits/ToS; write real secrets; edit business logic or `tests/unit/**` |
| `tester` | write failing spec tests FIRST (A2), then verify acceptance criteria, edge cases, integration tests & coverage | `tests/unit/**`, `tests/integration/**`, `tests/e2e/**`, `tests/conftest.py` | edit `src/**`, `infra/**`, `migrations/**` |

- `coder` and `network-admin` CANNOT touch `tests/unit/**` or `tests/integration/**` — they cannot weaken `tester`'s tests (A1 + A2).
- Parallel tickets MUST run in separate git worktrees `.worktrees/<branch>` (`scripts/worktree.py`, A3) AND have non-overlapping `## Scope`. Anything touching `db/models.py` or `migrations/` is serialized.

## 5. Ticket lifecycle — Test-First + Worktree + Scope Gate (A1, A2, A3)
```
Todo → SpecTests (tester writes RED tests in worktree) → InProgress (coder | network-admin makes tests GREEN)
     → Verify (tester checks edge cases + coverage) → Review (supervisor: check_scope.py + CHECK + diff) → Done (merge)
                    ↑____________ FAIL, max 3 rounds ____________|                                          └→ Blocked
```
1. **Plan**: supervisor creates `docs/tasks/T-xxx.md` (§6) with machine-parseable `## Scope`, creates worktree `.worktrees/t-xxx-...` (A3), updates BOARD.
2. **Fixture prep (A4, once per API)**: before adapter tickets, `network-admin` runs `scripts/record_fixtures.py` once to capture real trimmed responses (≤ 20 KB) + `tests/fixtures/MANIFEST.json`.
3. **SpecTests (A2)**: `tester` works in the ticket's worktree, writes tests proving every acceptance criterion (using recorded fixtures), confirms they fail (RED) for the right reason, and reports `SPEC_READY`.
4. **Implement**: `coder` or `network-admin` works in the same worktree until all tests pass (GREEN) and `ruff` + `mypy` are clean. Runs `scripts/check_scope.py --ticket ... --role ...` before reporting `DONE`.
5. **Verify**: `tester` runs unit + integration (if DB touched), adds nasty edge-case tests, checks ≥ 80 % coverage on `pipeline/`, `search/`, `sources/`, and reports `PASS` or `FAIL` (with 3–5 line repro).
6. **Review & Merge**: supervisor runs `check_scope.py` (A1) + `CHECK` (including S1 `check_recall.py`), inspects `git diff --stat` + key hunks, commits, merges worktree branch, removes worktree, sets BOARD `Done`.

## 6. Formats
**BOARD** (`docs/tasks/BOARD.md`):
```markdown
# BOARD (milestone: M1)
| ID | Title | Owner | Status | Branch |
|----|-------|-------|--------|--------|
| T-003 | arXiv adapter | coder | Verify | t-003-arxiv |
## Blocked
- T-007: <one precise question for human> (date)
## Decisions log
- 2026-12-13: D1 Gemini · D2 single-user/127.0.0.1 · D3 max 10k/query · S1–S3 · A1–A4.
```
**Ticket** (`docs/tasks/T-xxx.md`) — `## Scope` paths are parsed by `scripts/check_scope.py`:
```markdown
# T-003 arXiv adapter
Owner: coder · Milestone: M1 · Depends: T-001, T-002 · Branch: t-003-arxiv
## Goal
Implement arXiv Atom adapter against recorded fixtures.
## Scope
- edit: src/arxivlm/sources/arxiv.py, src/arxivlm/sources/__init__.py
- test: tests/unit/sources/test_arxiv.py
- read: src/arxivlm/sources/base.py, src/arxivlm/sources/http.py, tests/fixtures/arxiv/sample.xml
## Acceptance criteria
- [ ] Parse Atom → PaperIn (title, abstract, first_published=v1, authors, doi, journal_ref→venue, versionless arxiv_id)
- [ ] Date-range splitting & pagination; uses shared "arxiv" limiter from http.py
## Out of scope
Dedup, embedding.
```
**Subagent report** (mandatory, ≤ 15 lines):
```
STATUS: SPEC_READY | DONE | PASS | FAIL | BLOCKED
TICKET: T-xxx
WORKTREE: .worktrees/t-xxx-...
CHANGED: path (+N/-M), …
TESTS: <command> → <one-line result>
NOTES: ≤ 5 bullets (decisions, risks, cross-role requests)
BLOCKER: only if BLOCKED — one precise question
```

## 7. Autonomy & escalation
**Decide yourself (log notable ones in Decisions log):** libraries in ARCHITECTURE §6 · code/tests/refactors · dev-DB migrations ·
fixing lint/type/test/recall failures · creating tickets & worktrees · local commits/merges · retry/rate-limit/budget defaults.

**STOP and ask the human only for:** new paid service or missing API key needed for live paid call · secrets · `git push` ·
destructive ops on non-dev data · architecture change or changing D1–D3/S1–S3 · anything violating a source's ToS · 3 failed rounds on one ticket.
When blocked: record in BOARD `## Blocked` and continue all unblocked tickets first.

## 8. Efficiency rules (mandatory)
- **Tokens/time**: `rg -n` first, read line ranges only. Never read `uv.lock`, `data/`, `*.parquet`, `.venv/`, old migrations, or fixture bodies (unless editing). Don't re-read files just written. Trim output (`-q`, `--tb=short`, `| tail -n 40`). Narrowest test first. Batch independent tool calls.
- **Space**: `halfvec(384)` (pgvector ≥ 0.8) + HNSW; no raw API payload persistence (`content_hash` only); fixtures ≤ 20 KB; Parquet+zstd in `data/exports/` (git-ignored, TTL cleanup); `fastembed` ONNX only — NEVER add `torch`, `transformers`, `scikit-learn`, or `redis`; worktrees share `uv` cache and are removed right after merge.

## 9. Code conventions & testing
- Python 3.12, fully typed, async I/O (`httpx.AsyncClient`, `asyncpg`, SQLAlchemy 2 async). Pydantic v2 at boundaries.
- Adapters implement `SourceAdapter` and reuse `sources/http.py`. Config via `core/config.py` (`ARXIVLM_` prefix).
- `structlog` JSON logs (`query_id`, `source`); no `print`. Custom exceptions in `core/errors.py`.
- Prompts in `llm/prompts/*.md`. LLM calls go through `llm/client.py` + `llm/budget.py` (S3), output validated by Pydantic with deterministic fallback. Stats computed by SQL tools, topic clusters by numpy k-means — never by the LLM.
- Unit tests never hit the network (`respx` + A4 recorded fixtures) and always mock LiteLLM. `integration` = compose DB. `e2e` = live APIs (manual/demo only). Coverage ≥ 80 % on `pipeline/`, `search/`, `sources/`.

## 10. Git & Definition of Done
Branch `t-xxx-short-name` in `.worktrees/t-xxx-short-name`. Conventional commits. Pre-commit hook runs `scripts/check_scope.py`.
Only supervisor commits/merges, only when `tester` = PASS + `check_scope.py` = OK + `CHECK` (ruff + mypy + unit + `check_recall.py`) = green + BOARD updated. Never commit `.env`, `data/`, `.worktrees/`, secrets.

## 11. Gotchas
- **arXiv**: ≤ 1 req/3 s, 1 connection, Atom XML; strip version (`2401.01234v2 → 2401.01234`); `published` = v1 date; split large crawls by `submittedDate` windows.
- **OpenAlex**: rebuild abstract from `abstract_inverted_index`; `mailto` polite pool / API key; cursor paging (`per-page=200`).
- **Crossref**: `mailto` polite pool; strip JATS XML tags from abstract; cursor paging (`rows` ≤ 1000).
- **Semantic Scholar**: concurrency 1, honor `Retry-After`; use `/graph/v1/paper/search/bulk` (relevance endpoint caps ~1000).
- **PubMed**: `esearch` (`usehistory=y`, ~10k cap) → `efetch` XML batches of 200; ≤ 3 req/s without key.
- **Dedup**: normalize DOI (lowercase, strip `https://doi.org/` & `doi:`). Match order: DOI → arXiv id → PMID → `title_hash` + first-author-surname + year±1. `first_published` = MIN date across sources (`date_source` tracked).
- **pgvector**: HNSW returns ≤ `hnsw.ef_search` rows (default 40) → set `ef_search=1000` + `hnsw.iterative_scan=relaxed_order` for discovery; use EXACT cosine over `query_results` candidates for dataset ranking (ARCHITECTURE §3.6).
- **Gemini**: structured output (`response_format`) for planner; context caching for repeated `/ask`; meter every call in `llm_usage` (S3).

---

## Appendix — one-time bootstrap (agents: skip)
```bash
echo "@docs/AGENTS.md" > CLAUDE.md && ln -sf docs/AGENTS.md AGENTS.md
mkdir -p .claude/agents docs/tasks .worktrees && cp docs/agents/*.md .claude/agents/
ln -sf ../../scripts/pre_commit_hook.sh .git/hooks/pre-commit
```
