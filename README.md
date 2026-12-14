# arxivLM

**Query-driven scientific-paper search engine, bibliometric analytics, and grounded LLM Q&A.**

`arxivLM` takes a natural-language research query (English or Vietnamese), plans structured multi-source queries, checks local PostgreSQL hybrid coverage first, fans out across official scholarly APIs (**arXiv, OpenAlex, Crossref, Semantic Scholar, PubMed**), deduplicates and merges metadata, embeds abstracts locally via ONNX (`fastembed`), ranks candidates with **exact cosine + FTS Reciprocal Rank Fusion (RRF)**, freezes immutable versioned datasets (`Parquet/CSV/JSONL`), and answers questions using **Gemini** RAG + parameterized SQL/clustering tools with verified `[n]` citations.

---

## Key Features

- **5 Official Scholarly Sources:** Concurrent rate-limited adapters for arXiv, OpenAlex, Crossref, Semantic Scholar (`/paper/search/bulk`), and PubMed (`esearch` + `efetch`), sharing a single HTTP/2 client with retries and circuit breakers.
- **Cross-Source Deduplication & Merge:** Union-find dedup across `DOI → arXiv ID → PMID → (title_hash + first-author surname + year ± 1)`, keeping earliest `first_published`, longest abstract, authoritative venue, and max citations.
- **Hybrid Retrieval (pgvector + FTS):** `halfvec(384)` multilingual ONNX embeddings (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`, zero `torch`), HNSW discovery + exact cosine/RRF dataset ranking up to 10,000 papers/query.
- **Dataset Versioning & Watch Queries (S2):** Immutable `dataset_versions` snapshots (`sha256_manifest`) and scheduled incremental watches reporting `"N new papers"`.
- **Grounded RAG & SQL/Cluster Tools:** Top-150 RAG context with Gemini context caching, 8 parameterized SQL tools (`count_by_year`, `top_venues`, `top_authors`, `top_cited_papers`, etc.), and pure-NumPy k-means++ topic clustering.
- **Cost Guardrails & Recall Gate (S1 & S3):** Per-query token/USD and daily UTC USD caps metered in `llm_usage` (`GET /stats/cost`), plus a 20-query recall benchmark gate (`scripts/check_recall.py`).
- **Single-User Local UI & AI Harness Ready:** FastAPI + Jinja2 + HTMX + SSE bound strictly to `127.0.0.1:8000`, usable via browser, `curl`, Docker Compose, or directly by AI harnesses (Antigravity, Claude Code, Gemini CLI).

---

## Quick Start

```bash
# 1. Configure environment
cp infra/.env.example .env
# Edit .env and set ARXIVLM_CONTACT_EMAIL and GEMINI_API_KEY (optional for fallback mode)

# 2. Start PostgreSQL 16 + pgvector and run migrations
docker compose -f infra/docker-compose.yml up -d db
uv run alembic upgrade head

# 3. Start Web UI & API (http://127.0.0.1:8000)
uv run uvicorn arxivlm.api.main:app --host 127.0.0.1 --port 8000

# (Optional) Run background worker for scheduled watch queries
uv run python -m arxivlm.worker
```

Full usage variants (Docker Compose, REST API, Polars/Jupyter, local Ollama, AI harness integration) are documented in [docs/USER_GUIDE.md](docs/USER_GUIDE.md).

---

## Documentation

- [User Guide & AI Harness Integration](docs/USER_GUIDE.md)
- [System Architecture](docs/ARCHITECTURE.md)
- [Agent Workflow & Rules](docs/AGENTS.md)
- [Task Board](docs/tasks/BOARD.md)

---

## Development & Verification

```bash
uv run ruff check .
uv run mypy src
uv run pytest -q tests/unit
uv run pytest -q -m integration   # requires running Postgres+pgvector container
uv run python scripts/check_recall.py
```
