# `arxivLM` User Guide

> Query-driven scientific-paper search engine with multi-source crawling, deduplication, hybrid retrieval (FTS + `halfvec` vectors), versioned datasets (`Parquet/CSV/JSONL`), and grounded RAG Q&A with citations.

---

## Table of Contents
1. [Installation & Quick Start (5 Minutes)](#1-installation--quick-start-5-minutes)
2. [Using `arxivLM` with AI Harnesses (Antigravity, Claude Code, Gemini CLI)](#2-using-arxivlm-with-ai-harnesses-antigravity-claude-code-gemini-cli)
3. [Usage Variants](#3-usage-variants)
4. [API & Environment Reference](#4-api--environment-reference)
5. [Troubleshooting](#5-troubleshooting)

---

## 1. Installation & Quick Start (5 Minutes)

### 1.1 Environment Configuration (`.env`)
```bash
cd /home/tnd/arxivLM
cp infra/.env.example .env
```
Open `.env` and fill in at minimum:
- `ARXIVLM_CONTACT_EMAIL=your_email@domain.com` *(used in the polite `User-Agent` header for OpenAlex & Crossref polite pools).*
- `GEMINI_API_KEY=...` *(required for Gemini Flash query planning and Gemini Pro RAG answering; if unset, the system still runs in deterministic fallback mode using a built-in Vi→En glossary + SQL statistics + topic clustering).*
- *(Optional)* `OPENALEX_API_KEY`, `S2_API_KEY`, `NCBI_API_KEY` to raise rate limits for large crawls (up to 10,000 papers/query).

### 1.2 Start Database & Run Migrations (First Time)
```bash
docker compose -f infra/docker-compose.yml up -d db
uv run alembic upgrade head
```

### 1.3 Start Web UI & API
```bash
uv run uvicorn arxivlm.api.main:app --host 127.0.0.1 --port 8000
```
Open your browser at: **`http://127.0.0.1:8000`** *(binds strictly to `127.0.0.1` per single-user decision D2)*.

---

## 2. Using `arxivLM` with AI Harnesses (Antigravity, Claude Code, Gemini CLI)

**Short answer: YES — an AI running inside a harness can directly issue commands and control `arxivLM`.**

In harnesses equipped with terminal/shell execution (such as Antigravity, Claude Code, or Gemini CLI), the AI can interact with `arxivLM` in **3 ways**:

### Method A — Direct Terminal Calls (`curl` / Python) *(fastest, works out of the box)*
With the server (`uvicorn`) or `docker compose` running, simply ask the AI in plain language, for example:
> *"Use arxivLM at `http://127.0.0.1:8000` to search up to 500 papers on 'Graph Neural Networks for Drug Discovery', wait for the crawl to finish, export a Parquet file, and summarize the yearly trends."*

The AI will automatically run `curl` or Python commands to call `POST /search`, fetch `GET /search/{id}/stats`, download `/dataset?format=parquet`, or query `POST /ask`.

### Method B — Hybrid Mode: **`arxivLM` as Data Engine + Harness AI as Analyst** *(saves `GEMINI_API_KEY`)*
If you already pay for a strong model inside Antigravity and **do not want to spend extra `GEMINI_API_KEY` quota** on Q&A synthesis:
1. Let `arxivLM` handle the heavy lifting: multi-source crawling (arXiv, OpenAlex, Crossref, Semantic Scholar, PubMed), deduplication, SQL statistics (`by_year`, `top_venues`, `top_authors`, `top_cited_papers`), and `topic_clusters`.
2. Ask the harness AI to read the JSON from `GET /search/{id}/stats` and `GET /search/{id}/papers` (or read `data/exports/*.jsonl` / `.parquet` with `polars`), and synthesize the final answer using the harness model itself.

### Method C — Register `arxivLM` as a Permanent Antigravity Skill
To make the AI **always know how to use `arxivLM`** in every new conversation without repeating URLs or endpoints, create a skill file at `~/.gemini/antigravity/skills/arxivlm/SKILL.md` (or `.agent/skills/arxivlm/SKILL.md` in your workspace):

```markdown
---
name: arxivlm
description: Search scholarly papers, compute SQL bibliometric stats, export Parquet/CSV/JSONL datasets, and run grounded Q&A via the local arxivLM engine (http://127.0.0.1:8000).
---
# Using arxivLM
1. Ensure DB & API are up (`curl -sf http://127.0.0.1:8000/healthz`). If down, start `docker compose -f /home/tnd/arxivLM/infra/docker-compose.yml up -d db` and `uv run uvicorn arxivlm.api.main:app --host 127.0.0.1 --port 8000`.
2. Start a synchronous search:
   `curl -s -X POST http://127.0.0.1:8000/search -H 'Content-Type: application/json' -d '{"query":"<QUERY>","max_papers":500,"wait":true}'`
3. Fetch SQL stats + numpy topic clusters: `curl -s http://127.0.0.1:8000/search/<query_id>/stats`
4. Fetch top ranked papers: `curl -s 'http://127.0.0.1:8000/search/<query_id>/papers?page=1&page_size=30'`
5. Export dataset: `curl -s -o out.parquet 'http://127.0.0.1:8000/search/<query_id>/dataset?format=parquet'`
6. Grounded RAG Q&A: `curl -s -X POST http://127.0.0.1:8000/ask -H 'Content-Type: application/json' -d '{"query_id":"<query_id>","question":"<QUESTION>"}'`
```

> **Tip:** To have Antigravity open the visual web workspace directly, ask *"open `http://127.0.0.1:8000` in the browser and search for..."* — Antigravity will delegate to its `browser` subagent.

---

## 3. Usage Variants

### Variant 1: HTMX Web UI (Interactive Research Workspace)
Best for interactive visual exploration:
1. Run `uv run uvicorn arxivlm.api.main:app --host 127.0.0.1 --port 8000`.
2. Visit `http://127.0.0.1:8000`, enter a query (English or Vietnamese), set optional year filters (`year_from`, `year_to`), and choose `max_papers` (≤ 10,000).
3. Watch live per-source crawl progress via SSE, inspect yearly/venue tables and 6 topic clusters, download datasets (`.parquet`, `.csv`, `.jsonl`), enable periodic `Watch`, and ask questions in the RAG Q&A panel.

### Variant 2: Full Docker Compose Stack (Always-On / Background)
Best for running `db` + `api` + `worker` continuously in isolated containers:
```bash
cp infra/.env.example infra/.env   # set GEMINI_API_KEY & ARXIVLM_CONTACT_EMAIL
docker compose -f infra/docker-compose.yml up -d --build
docker compose -f infra/docker-compose.yml logs -f api worker
```
The API remains bound to `127.0.0.1:8000`. For remote access, use an SSH tunnel:
```bash
ssh -N -L 8000:127.0.0.1:8000 user@your-server
```

### Variant 3: Pure REST API (`curl` / Automation Scripts)
**Synchronous search (`wait: true`, returns once complete):**
```bash
curl -s -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Current research trends in machine learning", "filters": {"year_from": 2022}, "max_papers": 1000, "wait": true}' | jq .
```

**Asynchronous search + SSE progress stream (`wait: false`):**
```bash
QID=$(curl -s -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "retrieval augmented generation medical QA", "max_papers": 2000}' | jq -r '.query_id')

curl -N "http://127.0.0.1:8000/search/$QID/events"
```

**Grounded RAG Q&A & Dataset Export:**
```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d "{\"query_id\": \"$QID\", \"question\": \"What are the main research directions and most-cited papers?\"}" | jq .

curl -s -o dataset.parquet "http://127.0.0.1:8000/search/$QID/dataset?format=parquet"
```

### Variant 4: Deep Data Analysis with Python / Polars / Jupyter
Exported datasets (zstd-compressed Parquet by default) load directly into Python for custom filtering, statistics, or plotting:
```python
import polars as pl

df = pl.read_parquet("data/exports/demo_ml_trends.parquet")
print(df.shape)
print(df.select(["rank", "first_published", "venue", "citation_count", "title"]).head(10))

# Filter recent papers from 2023+ with >= 100 citations
top_recent = df.filter(
    (pl.col("first_published") >= pl.date(2023, 1, 1)) & (pl.col("citation_count") >= 100)
).sort("citation_count", descending=True)
```

### Variant 5: Local Offline LLM (Ollama) or Other Providers (OpenAI / Claude)
Powered by **LiteLLM**, you can switch planner and answer models solely via `.env` (zero code changes). For example, using **Ollama** locally:
```env
ARXIVLM_LLM_PLANNER_MODEL=ollama/qwen2.5:3b
ARXIVLM_LLM_ANSWER_MODEL=ollama/qwen2.5:3b
```
Or Claude / OpenAI:
```env
ARXIVLM_LLM_PLANNER_MODEL=anthropic/claude-3-5-haiku-latest
ARXIVLM_LLM_ANSWER_MODEL=anthropic/claude-3-7-sonnet-latest
ANTHROPIC_API_KEY=...
```

### Variant 6: Periodic Field Monitoring & Dataset Versioning (S2)
Turn any query into a weekly automated literature digest while freezing immutable dataset snapshots (`v1`, `v2`, ...) for reproducibility:
```bash
# 1. Register a weekly watch (168 hours)
curl -s -X POST "http://127.0.0.1:8000/queries/$QID/watch" \
  -H "Content-Type: application/json" -d '{"interval_hours": 168}'

# 2. Trigger incremental check manually via API or worker CLI
curl -s -X POST "http://127.0.0.1:8000/watches/1/run"
uv run python -m arxivlm.worker --watch-due        # run once and exit (cron-friendly)
uv run python -m arxivlm.worker --poll-interval 60 # continuous background loop

# 3. Download exact historical snapshot v1 even after v2+ updates
curl -s -o v1.jsonl "http://127.0.0.1:8000/search/$QID/dataset?format=jsonl&version=1"
```

### Variant 7: Cost Guardrails & Recall Quality Gate (S1 & S3)
- **Inspect token & USD spend by day, model, and operation (S3):**
  ```bash
  curl -s http://127.0.0.1:8000/stats/cost | jq .
  ```
- **Run the 20-query recall regression gate (S1):**
  ```bash
  uv run python scripts/check_recall.py
  curl -s http://127.0.0.1:8000/eval/recall | jq .
  ```

---

## 4. API & Environment Reference

| Endpoint | Method | Description |
|---|---|---|
| `/` | `GET` | HTMX Web UI |
| `/healthz`, `/readyz` | `GET` | Liveness & PostgreSQL readiness probes |
| `/search` | `POST` | Plan & search (`wait=true` sync, `wait=false` returns `202` + SSE) |
| `/search/{id}` | `GET` | Status & per-source crawl progress |
| `/search/{id}/events` | `GET` | SSE stream (`planning → crawling → indexing → ready`) |
| `/search/{id}/papers` | `GET` | Paginated papers (`?page=1&page_size=20&sort=rank\|year\|citations`) |
| `/search/{id}/stats` | `GET` | SQL stats (`by_year`, `top_venues`, `top_authors`, `sources`, `top_cited_papers`, `topic_clusters`) |
| `/search/{id}/versions` | `GET` | List immutable dataset snapshots (`sha256_manifest`) |
| `/search/{id}/dataset` | `GET` | Download dataset (`?format=parquet\|csv\|jsonl&version=`) |
| `/queries/{id}/watch` | `POST` | Save periodic watch (`interval_hours`) |
| `/watches`, `/watches/{id}/run` | `GET` / `POST` | List watches & trigger immediate incremental crawl |
| `/ask` | `POST` | Grounded RAG Q&A with `[n]` citations & SQL tools (`stream=true` for SSE) |
| `/stats/cost` | `GET` | Token, cached token, and USD cost summary (S3) |
| `/eval/recall` | `GET` | Recall@10/20, MRR, nDCG@10 report (S1) |

See [infra/.env.example](file:///home/tnd/arxivLM/infra/.env.example) for all environment variables.

---

## 5. Troubleshooting

- **`/readyz` reports DB connection error:** Run `docker compose -f infra/docker-compose.yml up -d db && uv run alembic upgrade head`.
- **Semantic Scholar returns HTTP 429 on large crawls:** Normal without `S2_API_KEY`; `ScholarlyHttpClient` backs off and retries automatically while other sources (arXiv, OpenAlex, Crossref, PubMed) continue in parallel and redistribute budget. Set `S2_API_KEY` in `.env` for heavy usage.
- **`/ask` returns HTTP 429 `budget_exceeded`:** Per-query (`ARXIVLM_LLM_MAX_COST_USD_PER_QUERY`, default `$0.50`) or daily (`ARXIVLM_LLM_DAILY_BUDGET_USD`, default `$5.00`) cap reached. Check `GET /stats/cost` and adjust `.env` if needed.
- **`/ask` shows fallback mode notice:** `GEMINI_API_KEY` is not set in `.env` (or `uvicorn` was not restarted after editing `.env`).
