# Proposed Architecture — arxivLM

> Query-driven scientific-paper search engine + statistics + LLM Q&A.
> User searches → system crawls relevant metadata + abstracts using Hybrid Search → builds a versioned dataset → LLM answers and summarizes statistics grounded in that dataset.

---

## 1. Goals & Scope

| Goal | Details |
|---|---|
| **High Recall** | Collect sufficient relevant papers across official APIs (arXiv, OpenAlex, Crossref, Semantic Scholar, PubMed) with LLM query expansion and relevance-based pagination stopping. |
| **Clean Dataset** | Per paper: `title`, `abstract`, `first_published` (earliest known date), `authors`, `doi`, `venue` (journal/conference), and external source IDs. Deduplicated. |
| **Grounded Answers** | LLM answers strictly from the dataset with citations; all numerical statistics are computed by SQL tools, never counted by the LLM. |
| **Local-first** | Repeated or similar queries reuse existing local data and only crawl missing increments. |

### Fixed Decisions (2026-12-13)

| # | Decision | Design Implications |
|---|---|---|
| D1 | **Default LLM: Gemini** (via LiteLLM, configurable via env) | Planner = Gemini Flash (fast, cheap, structured JSON output); Answer = Gemini Pro (long context → larger RAG top-k); context caching for follow-up questions on the same dataset. Requires `GEMINI_API_KEY`. |
| D2 | **Single-user, no auth** | No users/tenants tables, no login, no per-user rate limiting; API binds `127.0.0.1` only; 1 worker process is sufficient. |
| D3 | **Max 10,000 papers / query** (after dedup) | Raw crawl budget ~15,000 records/query dynamically split across sources; **exact** scoring over the query's candidate set instead of ANN; LLM uses RAG top-k + SQL stats tools + topic clusters instead of stuffing all papers. |
| S1 | **Recall Benchmark Gate** | ~20 reference queries with ground-truth papers (from systematic reviews/surveys); measures Recall@K, Precision@K, MRR, nDCG@K; regression below `benchmarks/baseline.json` blocks commits. |
| S2 | **Watch Queries & Dataset Versioning** | Saved queries run scheduled incremental crawls and report `"N new papers"`; each completed ranking freezes an immutable `dataset_versions` snapshot (`sha256_manifest`) for 100% reproducibility. |
| S3 | **Gemini Cost Guardrails** | Every LLM call is metered in `llm_usage` (tokens, cached_tokens, USD, latency); pre-call check enforces per-query token/USD caps and daily USD cap; exposed via `GET /stats/cost`. |

**Non-goals:** no PDF/full-text downloads, no publisher HTML scraping, no paywall bypassing, no rate-limit evasion (rotating IPs/proxies is **prohibited**).

---

## 2. High-Level Flow

```mermaid
flowchart TD
    U["User query"] --> API["FastAPI /search"]
    API --> QP["Query Planner (Gemini Flash)"]
    QP --> LS["Local Hybrid Search (Postgres FTS + pgvector)"]
    LS --> CC{"Coverage sufficient & cache fresh?"}
    CC -- "Yes" --> RR
    CC -- "No" --> Q["Job queue (procrastinate / Postgres)"]
    Q --> CR["Crawler fan-out (async)"]
    CR --> S1["arXiv"]
    CR --> S2["OpenAlex"]
    CR --> S3["Crossref"]
    CR --> S4["Semantic Scholar"]
    CR --> S5["PubMed"]
    S1 & S2 & S3 & S4 & S5 --> N["Normalize"]
    N --> D["Dedup & Merge"]
    D --> E["Embed (fastembed ONNX)"]
    E --> DB[("PostgreSQL 16 + pgvector")]
    DB --> RR["Hybrid Retrieval (RRF) + Rerank"]
    RR --> DS["Dataset builder + Stats"]
    DS --> EX["Export Parquet / CSV / JSONL"]
    DS --> LLM["Gemini Pro Answer (RAG + stats tools)"]
    LLM --> U
```

### Request Sequence

```mermaid
sequenceDiagram
    participant U as User
    participant A as API
    participant P as Planner(LLM)
    participant W as Worker
    participant S as Sources
    participant DB as Postgres
    participant L as LLM
    U->>A: POST /search {query}
    A->>P: plan(query)
    P-->>A: QueryPlan (keywords, semantic query, filters)
    A->>DB: local hybrid search + coverage check
    alt low coverage or expired cache
        A->>W: enqueue crawl jobs (1 job / source)
        A-->>U: 202 {query_id} + SSE stream
        W->>S: paged API calls (rate-limited)
        S-->>W: raw records
        W->>DB: normalize → dedup → embed → upsert
        W-->>U: SSE progress (per source counts)
    end
    A->>DB: hybrid retrieval (RRF) + rerank → query_results
    U->>A: POST /ask {query_id, question}
    A->>L: context (top-k abstracts) + tools (stats SQL)
    L-->>U: answer + citations [DOI]
```

---

## 3. Detailed Components

### 3.1 Query Planner (`pipeline/planner.py`)
- Uses **Gemini Flash** (`ARXIVLM_LLM_PLANNER_MODEL`, e.g. `gemini/gemini-2.5-flash`) with structured output (`response_format` = JSON schema from Pydantic `QueryPlan`), validated by Pydantic:

```json
{
  "intent": "papers on retrieval-augmented generation for medical QA",
  "language": "vi",
  "semantic_query": "retrieval-augmented generation medical question answering",
  "keywords": {"must": ["retrieval-augmented generation"], "should": ["RAG", "medical QA", "clinical"], "not": []},
  "source_queries": {
    "arxiv": "abs:\"retrieval augmented generation\" AND (abs:medical OR abs:clinical)",
    "pubmed": "(retrieval augmented generation[tiab]) AND (question answering[tiab])",
    "openalex": "retrieval augmented generation medical question answering"
  },
  "filters": {"year_from": 2020, "year_to": null, "types": ["article", "preprint"]},
  "max_papers": 10000
}
```
- Non-English / Vietnamese queries are translated into English for keyword search; semantic search uses a multilingual embedding model.
- **Fallback:** on LLM error, invalid JSON, or missing API key → deterministic Vi→En glossary + raw query fallback for all sources.
- Plans are cached by `fingerprint = sha256(normalize(query) + filters)`.

### 3.2 Local-First & Coverage Check
1. Run hybrid search on the existing DB.
2. If `fingerprint` was crawled within TTL (default 7 days) **and** results with score ≥ τ ≥ `N_min` → return immediately.
3. If previously crawled but TTL expired → **incremental crawl**: fetch only records newer than `last_crawled_at` per source.
4. Otherwise → full crawl.

### 3.3 Crawler (`pipeline/crawler.py`, `sources/*`)
- Each source implements `SourceAdapter`:
```python
class SourceAdapter(Protocol):
    name: str
    async def search(self, plan: QueryPlan, cursor: str | None) -> Page[RawPaper]: ...
    def to_paper(self, raw: RawPaper) -> PaperIn: ...
```
- `sources/http.py` (owned by `network-admin`): single shared `httpx.AsyncClient` (HTTP/2, keep-alive, timeouts), **per-source rate limiters** (`aiolimiter`), `tenacity` retries (exponential backoff + jitter, honoring `Retry-After`), per-source circuit breaker, and polite `User-Agent` with contact email.
- **Crawl budget (D3):** target `max_papers = 10,000` relevant, deduplicated papers. Raw budget `crawl_budget = 1.5 × max_papers = 15,000` records/query split across active sources; unused budget from exhausted sources is **redistributed** dynamically.
- **Pagination stopping condition:** each source stops when
  `ratio of new papers with cosine(query, abstract) ≥ τ on the last page < 20%` **or** source budget exhausted **or** no more results.
  The entire job stops early once unique relevant papers ≥ 10,000.

| Source | Endpoint | Limits | Notes |
|---|---|---|---|
| arXiv | `export.arxiv.org/api/query` | 1 req / 3 s, 1 connection | Atom XML; `published` = v1 date; `arxiv:doi`, `arxiv:journal_ref`; 500–1000/page (split large crawls by `submittedDate` windows) |
| OpenAlex | `api.openalex.org/works?search=` | polite pool via `mailto` / API key | `abstract_inverted_index`; **cursor paging** (`per-page=200`); `cited_by_count` |
| Crossref | `api.crossref.org/works?query=` | polite pool via `mailto` | JATS XML abstracts (often missing); **cursor** (`rows` ≤ 1000); authoritative venue/DOI metadata |
| Semantic Scholar | `/graph/v1/paper/search/bulk` | strict without key | relevance endpoint caps ~1,000 → use **bulk search** (token paging); concurrency = 1 |
| PubMed | E-utilities `esearch` + `efetch` | 3 req/s (10 with key) | `esearch` caps ~10,000 IDs → `usehistory=y`, `efetch` batches of 200; biomedical, PMID, MeSH |

### 3.4 Normalize & Dedup (`pipeline/normalize.py`, `pipeline/dedup.py`)
- **Normalize:** lowercase DOI + strip `https://doi.org/`; strip arXiv version; title → NFKC, lowercase, strip punctuation → `title_hash`; author names; strip JATS/HTML from abstract; parse dates.
- **Dedup priority:** `doi` → `arxiv_id` → `pmid` → (`title_hash` + first-author surname + year ± 1).
- **Field-level merge:**
  - `first_published` = MIN across all known dates (track `date_source`).
  - `abstract` = longest non-empty abstract (prefer arXiv/PubMed on ties).
  - `venue` = Crossref > OpenAlex > Semantic Scholar > PubMed > arXiv `journal_ref`.
  - `sources[]` = union of sources; preserve all external IDs.

### 3.5 Embedding & Index (`pipeline/embed.py`, `pipeline/index.py`)
- `fastembed` (ONNX, CPU, zero `torch` → much smaller Docker image).
- 384-d multilingual model (`sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`). Embedded text = `title + ". " + abstract`.
- Differential embedding: embed ONLY **new or changed** papers (`content_hash`), batched 64–256.
- Stored as `halfvec(384)` + HNSW (`m=16, ef_construction=64`).

### 3.6 Hybrid Retrieval (`search/hybrid.py`)
- **Lexical:** `tsvector` generated column (title weight A, abstract weight B) + `websearch_to_tsquery`, ranked with `ts_rank_cd`.
- **Semantic:** cosine `embedding <=> :qvec`.
- **Fusion:** Reciprocal Rank Fusion, `k = 60`.

Two modes (D3 10,000-paper scale):

| Mode | When | How |
|---|---|---|
| **Discovery (ANN)** | Local-first search across the whole DB | HNSW with `SET LOCAL hnsw.ef_search = 1000` + `hnsw.iterative_scan = relaxed_order` (pgvector ≥ 0.8). |
| **Dataset (exact)** | Ranking a query's candidate set | **Exact** cosine + `ts_rank_cd` RRF over `query_results` candidates (< 1 s, zero approximation loss). |

- **Rerank (optional, config-gated):** multilingual cross-encoder via `fastembed` (`jinaai/jina-reranker-v2-base-multilingual`) on **top 200** only (for RAG).
- Results saved to `query_results` (`rrf_score`, `cosine`, `rerank_score`, `rank`, `in_dataset`).

### 3.7 Dataset & Statistics (`export/dataset.py`, `llm/tools.py`)
- Dataset = `query_results.in_dataset = true` (≤ 10,000 rows, ordered by `rank`). Exported via `polars`: Parquet (zstd, default), CSV, JSONL.
- Precomputed SQL stats: papers by year, top venues, top authors, source distribution, top cited papers, and pure-NumPy k-means topic clusters.

### 3.8 LLM Answering (`llm/answer.py`)
- **Model:** Gemini Pro (`ARXIVLM_LLM_ANSWER_MODEL`, e.g. `gemini/gemini-2.5-pro`), streaming.
- **RAG:** top-k (default **150**, configurable) abstracts placed in context, each labeled `[n] title — venue, year, DOI`. Never stuffs all 10,000 papers.
- **Context caching:** follow-up questions on the same `query_id` reuse cached context (`cache_control`).
- **Safe parameterized tools:** `count_by_year`, `top_venues`, `top_authors`, `source_distribution`, `top_cited_papers`, `search_within`, `get_papers`, `topic_clusters` (no free-form text-to-SQL).
- System prompt enforces dataset-only grounding, `[n]` citations, and matching the user's language.

### 3.9 Recall Benchmark Gate — S1 (`eval/benchmark.py`, `benchmarks/`)
- ~20 reference queries in `benchmarks/recall_queries.json` with ground-truth papers and distractors.
- Measures `Recall@K`, `Precision@K`, `MRR`, `nDCG@K` against `benchmarks/baseline.json`.
- `scripts/check_recall.py` blocks commits if any gated metric drops by > `0.005`.

### 3.10 Watch Queries & Dataset Versioning — S2 (`pipeline/watch.py`, `export/versioning.py`)
- **Dataset Versioning:** every completed ranking creates an immutable `dataset_versions` snapshot (`version_num`, `paper_count`, `sha256_manifest`) + `dataset_version_items`.
- **Saved Watch Queries:** `query_watches` + `watch_runs` track scheduled incremental crawls and report `"N new papers"`.

### 3.11 Gemini Cost Guardrails — S3 (`llm/budget.py`)
- `llm_usage` meters every LLM call (`prompt_tokens`, `completion_tokens`, `cached_tokens`, `cost_usd`, `latency_ms`).
- Pre-call `check_budget(query_id)` enforces per-query token/USD caps (`200000` / `$0.50`) and daily UTC USD cap (`$5.00`), raising `BudgetExceededError` when exceeded.

---

## 4. Data Model

```mermaid
erDiagram
    PAPERS ||--o{ PAPER_AUTHORS : has
    AUTHORS ||--o{ PAPER_AUTHORS : writes
    QUERIES ||--o{ QUERY_RESULTS : produces
    PAPERS ||--o{ QUERY_RESULTS : appears_in
    QUERIES ||--o{ CRAWL_JOBS : triggers
    QUERIES ||--o{ DATASET_VERSIONS : snapshots
    DATASET_VERSIONS ||--o{ DATASET_VERSION_ITEMS : freezes
    QUERIES ||--o| QUERY_WATCHES : schedules
    QUERY_WATCHES ||--o{ WATCH_RUNS : logs
    QUERIES ||--o{ LLM_USAGE : meters
```

Core tables in PostgreSQL 16 + pgvector ≥ 0.8: `papers` (`halfvec(384)`, generated `tsv`, `lz4` abstract compression, GIN + HNSW indexes), `authors`, `paper_authors`, `queries`, `query_results`, `crawl_jobs`, `dataset_versions`, `dataset_version_items`, `query_watches`, `watch_runs`, and `llm_usage`.

---

## 5. API

| Method | Path | Description |
|---|---|---|
| `POST` | `/search` | `{query, filters?, max_papers?, wait?}` → `202 {query_id}` (or `200` if cache hit / `wait=true`) |
| `GET` | `/search/{id}/events` | SSE: `planning → crawling{source,count} → indexing → ready` |
| `GET` | `/search/{id}/papers?page=&sort=` | Paginated papers |
| `GET` | `/search/{id}/stats` | Precomputed SQL stats + topic clusters |
| `GET` | `/search/{id}/dataset?format=parquet\|csv\|jsonl&version=` | Download dataset (latest or pinned `version=N`) |
| `GET` | `/search/{id}/versions` | List dataset snapshots |
| `POST` | `/queries/{id}/watch` | Save query for periodic incremental updates |
| `GET` / `POST` | `/watches`, `/watches/{id}/run` | List watches / trigger immediate run |
| `POST` | `/ask` | `{query_id, question, version?, stream?}` → grounded answer + citations |
| `GET` | `/stats/cost` | Token & USD spend breakdown (S3) |
| `GET` | `/eval/recall` | Recall@K / nDCG@K benchmark report (S1) |
| `GET` | `/healthz`, `/readyz` | Liveness & DB readiness probes |

No auth (D2) — API binds `127.0.0.1` only. MVP UI: **FastAPI + Jinja2 + HTMX**.

---

## 6. Tech Stack

| Layer | Choice | Rationale |
|---|---|---|
| Language / pkg | Python 3.12, `uv` | Strong NLP/data ecosystem; fast lockfile |
| API | FastAPI, Pydantic v2 | Async, strict schemas, SSE |
| HTTP | httpx (HTTP/2) + tenacity + aiolimiter | Async, retry, per-source rate limiting |
| DB | PostgreSQL 16 + pgvector ≥ 0.8 | **Single DB** for metadata + FTS + vectors + queue |
| ORM / migrate | SQLAlchemy 2 (async, asyncpg), Alembic | Typed async SQL |
| Embedding / rerank | fastembed (ONNX) | No `torch`, CPU-friendly, slim images |
| LLM | **Gemini** (Flash: planner, Pro: answer) via LiteLLM | Structured output, long context, context caching |
| Clustering | Pure-NumPy k-means++ | Zero `scikit-learn` |
| Export | polars + pyarrow | Fast Parquet zstd, CSV, JSONL |
| Logging | structlog (JSON) | Structured logs with `query_id` |
| Test / Quality | pytest, pytest-asyncio, respx, ruff, mypy | Strict typing, offline unit tests |
| Deploy | Docker Compose (`db`, `api`, `worker`) | Simple single-machine deployment |

---

## 7. Roadmap Status

| Milestone | Scope | Status |
|---|---|---|
| **M0** | Scaffold, uv, ruff, mypy, pytest, compose db, Alembic, `check_scope.py`, `worktree.py`, A4 fixtures | **Done** (`T-001`, `T-002`) |
| **M1** | arXiv adapter + normalize + `papers` + FTS | **Done** (`T-003`) |
| **M2** | Embedding + pgvector + hybrid RRF + S1 Recall benchmark (`benchmarks/`) | **Done** (`T-004`, `T-007`) |
| **M3** | OpenAlex, Crossref, S2, PubMed + dedup/merge + worker + S2 Dataset Versioning | **Done** (`T-003`, `T-004`, `T-005`) |
| **M4** | Planner LLM + coverage check + incremental crawl + S2 Watch + S3 Cost guardrails | **Done** (`T-005`) |
| **M5** | Stats + export + `/ask` RAG + tool calling + `/stats/cost` | **Done** (`T-006`) |
| **M6** | HTMX UI, SSE, rerank, hardening + live demo | **Done** (`T-006`) |
