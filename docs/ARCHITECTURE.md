# Kiến trúc đề xuất — arxivLM

> Search engine thống kê báo khoa học **dựa trên query của người dùng** + LLM.
> Người dùng search → hệ thống crawl metadata + abstract liên quan bằng Hybrid Search → tạo dataset → LLM trả lời và thống kê dựa trên dataset đó.

---

## 1. Mục tiêu & phạm vi

| Mục tiêu | Chi tiết |
|---|---|
| **Recall cao** | Thu thập "đủ" bài liên quan từ nhiều nguồn (arXiv, OpenAlex, Crossref, Semantic Scholar, PubMed), mở rộng query bằng LLM, phân trang có điều kiện dừng theo độ liên quan. |
| **Dataset sạch** | Mỗi bài: `title`, `abstract`, `first_published` (ngày upload/công bố sớm nhất), `authors`, `doi`, `venue` (tên tạp chí/hội nghị), các ID nguồn. Đã dedup. |
| **Trả lời có căn cứ** | LLM chỉ trả lời dựa trên dataset, có trích dẫn; các con số thống kê được tính bằng SQL (tool), không để LLM tự đếm. |
| **Local-first** | Query lặp lại / gần giống → dùng dữ liệu đã có, chỉ crawl phần thiếu (incremental). |

### Quyết định đã chốt (2026-12-13)

| # | Quyết định | Hệ quả thiết kế |
|---|---|---|
| D1 | **LLM mặc định: Gemini** (qua LiteLLM, vẫn đổi được provider bằng env) | Planner = Gemini Flash (rẻ, nhanh, structured JSON output); Answer = Gemini Pro (context dài → RAG được nhiều abstract hơn); dùng context caching cho các câu hỏi nối tiếp trên cùng dataset. Cần `GEMINI_API_KEY`. |
| D2 | **Một người dùng, không auth** | Không có bảng users/tenant, không login, không rate-limit theo user; API chỉ bind `127.0.0.1`; 1 worker process là đủ. |
| D3 | **Tối đa 10 000 bài / query** (sau dedup) | Ngân sách crawl ~15 000 bản ghi thô/query chia động cho các nguồn; xếp hạng **chính xác (exact)** trên tập ứng viên thay vì ANN; LLM dùng RAG top-k + tool thống kê + gom cụm chủ đề thay vì đọc hết. |
| S1 | **Bộ đo Recall (Recall Benchmark Gate)** | ~20 query chuẩn có danh sách bài ground-truth (từ systematic review/survey); đo Recall@K, Precision@K, MRR, nDCG@K; tụt dưới baseline trong `benchmarks/baseline.json` → chặn commit. |
| S2 | **Theo dõi query định kỳ (Watch) & Dataset Versioning** | Query đã lưu tự chạy incremental crawl theo lịch (weekly/daily), báo "có N bài mới"; mỗi lần đóng băng kết quả tạo `dataset_versions` bất biến (có `sha256_manifest`) để tái lập đúng 100% dataset cũ. |
| S3 | **Giới hạn chi phí Gemini (Cost Guardrails)** | Ghi mọi lời gọi LLM vào `llm_usage` (token, cached_tokens, USD, latency); chặn trước khi gọi nếu vượt trần token/USD mỗi query hoặc ngân sách USD mỗi ngày; có API `GET /stats/cost`. |

**Non-goals:** không tải PDF/full-text, không scrape HTML của nhà xuất bản, không vượt paywall, không né rate-limit (xoay IP/proxy để lách chặn là **cấm**).

---

## 2. Luồng tổng quan

```mermaid
flowchart TD
    U["User query"] --> API["FastAPI /search"]
    API --> QP["Query Planner (Gemini Flash)"]
    QP --> LS["Local Hybrid Search (Postgres FTS + pgvector)"]
    LS --> CC{"Coverage đủ & cache còn hạn?"}
    CC -- "Có" --> RR
    CC -- "Không" --> Q["Job queue (procrastinate / Postgres)"]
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

### Sequence một request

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
    alt coverage thấp hoặc cache hết hạn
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

## 3. Thành phần chi tiết

### 3.1 Query Planner (`pipeline/planner.py`)
- Dùng **Gemini Flash** (`ARXIVLM_LLM_PLANNER_MODEL`, vd. `gemini/gemini-2.5-flash` — cập nhật theo model Flash mới nhất) với structured output (`response_format` = JSON schema sinh từ Pydantic `QueryPlan`), sau đó validate lại bằng Pydantic:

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
- Query tiếng Việt → planner dịch sang tiếng Anh cho keyword search; semantic query dùng model embedding đa ngôn ngữ.
- **Fallback:** LLM lỗi / JSON sai → dùng raw query cho tất cả nguồn.
- Cache plan theo `fingerprint = sha256(normalize(query) + filters)`.

### 3.2 Local-first & Coverage check
1. Chạy hybrid search trên DB hiện có.
2. Nếu `fingerprint` đã crawl trong TTL (mặc định 7 ngày) **và** số kết quả có score ≥ τ ≥ `N_min` → trả kết quả ngay.
3. Nếu crawl rồi nhưng quá TTL → **incremental crawl**: chỉ lấy bản ghi có ngày > `last_crawled_at` cho từng nguồn.
4. Ngược lại → full crawl.

### 3.3 Crawler (`pipeline/crawler.py`, `sources/*`)
- Mỗi nguồn là một `SourceAdapter`:
```python
class SourceAdapter(Protocol):
    name: str
    async def search(self, plan: QueryPlan, cursor: str | None) -> Page[RawPaper]: ...
    def to_paper(self, raw: RawPaper) -> PaperIn: ...
```
- `sources/http.py` (network-admin sở hữu): một `httpx.AsyncClient` dùng chung (HTTP/2, keep-alive, timeout), **rate limiter riêng từng nguồn** (`aiolimiter`), retry `tenacity` (exponential backoff + jitter, tôn trọng `Retry-After`), circuit breaker khi lỗi liên tục, User-Agent có email liên hệ.
- **Ngân sách crawl (D3):** mục tiêu tối đa `max_papers = 10 000` bài *liên quan, đã dedup*. Ngân sách thô `crawl_budget = 1.5 × max_papers = 15 000` bản ghi/query (bù cho trùng lặp + lọc liên quan), chia đều cho các nguồn đang hoạt động; nguồn nào cạn kết quả sớm thì phần dư được **chia lại** cho nguồn khác.
- **Điều kiện dừng phân trang** (cân bằng recall vs chi phí), mỗi nguồn dừng khi:
  `tỉ lệ bài mới có cosine(query, abstract) ≥ τ trong trang cuối < 20%` **hoặc** hết ngân sách của nguồn **hoặc** hết kết quả.
  Toàn job dừng sớm khi số bài liên quan duy nhất ≥ 10 000.
- **Thời gian ước tính** cho 1 query đầy 10 000 bài (lần đầu): crawl 1–5 phút (arXiv chậm nhất do 1 req/3 s), embed ~15 000 abstract trên CPU vài phút. Pipeline **streaming**: normalize/dedup/embed theo từng trang, SSE báo tiến độ, dataset dùng được dần (`partial: true`).
- Kích thước dataset 10 000 bài: Parquet zstd ~5–15 MB, CSV ~20–40 MB.
- (Tuỳ chọn, M6) **Citation snowballing** qua OpenAlex `referenced_works` / `cited_by` của top-k bài để tăng recall.

| Nguồn | Endpoint | Giới hạn (kiểm tra lại docs khi implement) | Ghi chú |
|---|---|---|---|
| arXiv | `export.arxiv.org/api/query` | 1 req / 3 s, 1 kết nối | Atom XML; `published` = ngày v1; `arxiv:doi`, `arxiv:journal_ref`; trang 500–1000 bản ghi (offset lớn có thể kém ổn định → chia nhỏ theo khoảng ngày `submittedDate`) |
| OpenAlex | `api.openalex.org/works?search=` | polite pool qua `mailto` / API key theo chính sách hiện hành | abstract dạng inverted index; **cursor paging** (`per-page=200`); có `cited_by_count` |
| Crossref | `api.crossref.org/works?query=` | polite pool qua `mailto` | abstract JATS (thường thiếu); **cursor** (`rows` ≤ 1000); metadata venue/DOI chuẩn nhất |
| Semantic Scholar | `/graph/v1/paper/search/bulk` | rất chặt nếu không có key | endpoint relevance thường giới hạn ~1 000 kết quả → dùng **bulk search** (token paging) để đạt nhiều hơn; concurrency = 1 |
| PubMed | E-utilities `esearch` + `efetch` | 3 req/s (10 với key) | `esearch` tối đa ~10 000 ID/query → dùng `usehistory=y`, `efetch` theo lô 200; Y sinh, có PMID, MeSH |

### 3.4 Normalize & Dedup (`pipeline/normalize.py`, `pipeline/dedup.py`)
- **Normalize:** DOI lowercase + bỏ `https://doi.org/`; arXiv ID bỏ version; title → NFKC, lowercase, bỏ dấu câu → `title_hash`; tên tác giả → "Last, First"; strip JATS/HTML khỏi abstract; ngày → `date`.
- **Khoá dedup theo thứ tự ưu tiên:** `doi` → `arxiv_id` → `pmid` → (`title_hash` + họ tác giả đầu + năm ±1).
- **Merge theo trường:**
  - `first_published` = MIN mọi ngày đã biết (lưu `date_source`).
  - `abstract` = bản dài nhất không rỗng (ưu tiên arXiv/PubMed).
  - `venue` = ưu tiên Crossref → OpenAlex → arXiv `journal_ref`.
  - `sources[]` = hợp các nguồn; giữ tất cả ID ngoài.
  - Preprint arXiv + bản journal có DOI → gộp làm 1 bài (nối qua `arxiv:doi` hoặc OpenAlex).

### 3.5 Embedding & Index (`pipeline/embed.py`, `pipeline/index.py`)
- `fastembed` (ONNX, CPU, không cần torch → image nhỏ hơn nhiều GB).
- Model đa ngôn ngữ 384 chiều (vd. `paraphrase-multilingual-MiniLM-L12-v2`, hoặc model e5 đa ngôn ngữ có trong danh sách hỗ trợ của fastembed). Văn bản embed = `title + ". " + abstract[:N tokens]`.
- Chỉ embed bài **mới hoặc thay đổi** (so `content_hash`). Batch 64–256.
- Lưu `halfvec(384)` + HNSW (`m=16, ef_construction=64`).

### 3.6 Hybrid Retrieval (`search/hybrid.py`)
- **Lexical:** `tsvector` generated column (title weight A, abstract weight B) + `websearch_to_tsquery`, xếp hạng `ts_rank_cd`. (Nâng cấp tuỳ chọn: ParadeDB `pg_search` cho BM25 thật.)
- **Semantic:** cosine `embedding <=> :qvec`.
- **Fusion:** Reciprocal Rank Fusion, k = 60.

Hai chế độ, vì dataset có thể tới 10 000 bài (D3):

| Chế độ | Khi nào | Cách làm |
|---|---|---|
| **Discovery (ANN)** | Bước local-first, tìm trên toàn DB | HNSW với `SET LOCAL hnsw.ef_search = 1000` + `hnsw.iterative_scan = relaxed_order` (pgvector ≥ 0.8). Lưu ý: không bật iterative scan thì HNSW chỉ trả tối đa `ef_search` dòng (mặc định 40). Ứng viên tìm được → thêm vào `query_results`. |
| **Dataset (exact)** | Xếp hạng tập ứng viên của query (crawl + discovery, thường ≤ 20–30k) | Tính cosine **chính xác** trên tập ứng viên (không cần ANN, < 1 s), không bỏ sót do xấp xỉ. |

```sql
-- Exact scoring trên tập ứng viên của một query
WITH c AS (
  SELECT p.id, p.tsv, p.embedding FROM query_results qr JOIN papers p ON p.id = qr.paper_id
  WHERE qr.query_id = :qid
    AND (:year_from::int IS NULL OR p.first_published >= make_date(:year_from, 1, 1))
), lex AS (
  SELECT id, row_number() OVER (ORDER BY ts_rank_cd(tsv, q) DESC) AS r
  FROM c, websearch_to_tsquery('english', :kw) q WHERE tsv @@ q
), sem AS (
  SELECT id, 1 - (embedding <=> :qvec) AS cos,
         row_number() OVER (ORDER BY embedding <=> :qvec) AS r
  FROM c
)
SELECT id, sem.cos,
       COALESCE(1.0/(60+lex.r), 0) + COALESCE(1.0/(60+sem.r), 0) AS rrf
FROM sem LEFT JOIN lex USING (id)
WHERE sem.cos >= :tau OR lex.r IS NOT NULL
ORDER BY rrf DESC
LIMIT :max_papers;   -- 10000
```
- **Rerank (tuỳ chọn, bật bằng config):** cross-encoder đa ngôn ngữ qua fastembed (vd. `jina-reranker-v2-base-multilingual`) chỉ cho **top 200** (dùng cho RAG), không rerank cả 10 000 bài.
- Kết quả ghi lại vào `query_results` (`rrf_score`, `cosine`, `rerank_score`, `rank`, `in_dataset`) → dataset của query **ổn định, tái lập được**.

### 3.7 Dataset & Thống kê (`export/dataset.py`, `llm/tools.py`)
- Dataset = các bài `query_results.in_dataset = true` (tối đa 10 000, theo `rank`). Export qua `polars` theo kiểu streaming/batch: Parquet (zstd, mặc định), CSV, JSONL.
- Thống kê dựng sẵn (SQL, có index): số bài theo năm, top venue, top tác giả, xu hướng tăng trưởng, phân bố nguồn, top bài theo citation.

### 3.8 LLM Answering (`llm/answer.py`)
- **Model:** Gemini Pro (`ARXIVLM_LLM_ANSWER_MODEL`, vd. `gemini/gemini-2.5-pro` — cập nhật theo model Pro mới nhất), streaming.
- **RAG:** nhờ context dài của Gemini, đưa top-k (mặc định **150**, cấu hình được) abstract đã rerank vào context (~40–60k token), mỗi bài kèm `[n] title — venue, year, DOI`. Không bao giờ nhồi cả 10 000 bài.
- **Context caching:** các câu hỏi nối tiếp trên cùng `query_id` dùng lại khối context đã cache (Gemini context caching) → giảm chi phí & độ trễ.
- **Tool calling cho thống kê:** LLM gọi các tool an toàn, có tham số kiểm soát (không cho viết SQL tự do):
  - `count_by_year(query_id, filters)`, `top_venues(query_id, n)`, `top_authors(query_id, n)`,
    `search_within(query_id, text, k)` (exact search trong dataset cho câu hỏi hẹp), `get_papers(ids)`,
    `topic_clusters(query_id, k)` (k-means trên embedding của dataset → kích thước cụm + 5 tiêu đề đại diện; LLM đặt tên cụm) cho câu hỏi tổng quan trên toàn bộ 10 000 bài.
- Prompt hệ thống: chỉ trả lời từ dataset; mọi khẳng định phải có trích dẫn `[n]`; nói rõ nếu dataset không đủ thông tin; trả lời theo ngôn ngữ của user.
- Provider-agnostic qua **LiteLLM**: mặc định Gemini (Flash cho planner, Pro cho answer); đổi provider chỉ bằng env. Lỗi/quota Gemini → retry có backoff, rồi trả lỗi rõ ràng (dataset vẫn dùng được).

### 3.9 Bộ đo Recall — S1 (`eval/benchmark.py`, `benchmarks/`)
- Bộ benchmark gồm ~20 query chuẩn trong `benchmarks/recall_queries.json`, lấy từ các systematic review / survey nổi tiếng (có tập bài ground-truth theo DOI / arXiv ID / tiêu đề chuẩn hoá) cùng corpus kiểm thử deterministic.
- Đo `Recall@K`, `Precision@K`, `MRR`, `nDCG@K`. Baseline lưu tại `benchmarks/baseline.json`.
- Mọi thay đổi ở `pipeline/`, `search/`, `sources/` phải chạy `scripts/check_recall.py`: nếu `Recall@K` hoặc `nDCG@K` giảm quá ngưỡng dung sai (`0.005`), gate trả exit code ≠ 0 và không cho commit.

### 3.10 Theo dõi query & Dataset Versioning — S2 (`pipeline/watch.py`, `export/versioning.py`)
- **Dataset Versioning:** mỗi khi một query hoàn tất xếp hạng (full hoặc incremental), hệ thống tạo bản ghi bất biến trong `dataset_versions` (`id`, `query_id`, `version_num`, `paper_count`, `sha256_manifest`, `created_at`) và chụp danh sách `(version_id, paper_id, rank, rrf_score, cosine)` vào `dataset_version_items`. Export hoặc `/ask` với `?version=N` luôn trả kết quả y hệt thời điểm chụp.
- **Saved Watch Queries:** bảng `query_watches` (`id`, `query_id`, `interval_hours`, `enabled`, `last_run_at`, `next_run_at`) + `watch_runs` (`id`, `watch_id`, `version_id`, `new_papers_count`, `new_paper_ids`, `ran_at`). Worker (hoặc CLI `python -m arxivlm.cli watch-due`) tự động chạy incremental crawl và ghi thông báo *"Có N bài mới"*.

### 3.11 Giới hạn chi phí Gemini — S3 (`llm/budget.py`)
- Bảng `llm_usage` ghi nhận mọi lần gọi LLM: `query_id`, `operation` (`plan` | `ask`), `model`, `prompt_tokens`, `completion_tokens`, `cached_tokens`, `cost_usd`, `latency_ms`, `created_at`.
- Kiểm tra ngân sách trước khi gọi (`check_budget(query_id)`):
  - Trần mỗi query: `ARXIVLM_LLM_MAX_TOKENS_PER_QUERY` (mặc định `200000`), `ARXIVLM_LLM_MAX_COST_USD_PER_QUERY` (mặc định `0.50`).
  - Trần mỗi ngày (UTC): `ARXIVLM_LLM_DAILY_BUDGET_USD` (mặc định `5.00`).
- Vượt trần → ném `BudgetExceededError` (planner tự hạ cấp sang deterministic lexical/multilingual fallback nếu bật `ARXIVLM_PLANNER_FALLBACK_ON_BUDGET=true`; `/ask` trả HTTP 429 kèm chi tiết chi phí, trong khi dataset và thống kê SQL vẫn hoạt động bình thường).

---

## 4. Mô hình dữ liệu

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
    PAPERS {
        uuid id PK
        text doi UK
        text arxiv_id UK
        text pmid UK
        text openalex_id
        text s2_id
        text title
        text abstract
        date first_published
        text date_source
        text venue
        int citation_count
        text_arr sources
        bytea title_hash
        bytea content_hash
        tsvector tsv
        halfvec embedding
    }
    AUTHORS {
        bigint id PK
        text name_norm UK
        text display_name
        text orcid
    }
    PAPER_AUTHORS {
        uuid paper_id FK
        bigint author_id FK
        smallint position
    }
    QUERIES {
        uuid id PK
        text raw_text
        bytea fingerprint UK
        jsonb plan
        timestamptz last_crawled_at
    }
    QUERY_RESULTS {
        uuid query_id FK
        uuid paper_id FK
        real rrf_score
        real cosine
        real rerank_score
        int rank
        bool in_dataset
    }
    CRAWL_JOBS {
        bigint id PK
        uuid query_id FK
        text source
        text status
        text cursor
        int fetched
        text error
    }
```

DDL rút gọn cho bảng chính:

```sql
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE papers (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
  doi text UNIQUE, arxiv_id text UNIQUE, pmid text UNIQUE,
  openalex_id text, s2_id text,
  title text NOT NULL, abstract text,
  first_published date, date_source text,
  venue text, citation_count int,
  sources text[] NOT NULL DEFAULT '{}',
  title_hash bytea NOT NULL, content_hash bytea NOT NULL,
  tsv tsvector GENERATED ALWAYS AS (
    setweight(to_tsvector('english', coalesce(title,'')), 'A') ||
    setweight(to_tsvector('english', coalesce(abstract,'')), 'B')) STORED,
  embedding halfvec(384),
  created_at timestamptz DEFAULT now(), updated_at timestamptz DEFAULT now()
);
CREATE INDEX ON papers USING gin (tsv);
CREATE INDEX ON papers USING hnsw (embedding halfvec_cosine_ops);
CREATE INDEX ON papers (title_hash);
CREATE INDEX ON papers (first_published);
ALTER TABLE papers ALTER COLUMN abstract SET COMPRESSION lz4;

-- Tập ứng viên + dataset của mỗi query (≤ ~30k ứng viên, ≤ 10 000 in_dataset)
CREATE TABLE query_results (
  query_id uuid REFERENCES queries(id) ON DELETE CASCADE,
  paper_id uuid REFERENCES papers(id) ON DELETE CASCADE,
  rrf_score real, cosine real, rerank_score real, rank int,
  in_dataset boolean NOT NULL DEFAULT false,
  PRIMARY KEY (query_id, paper_id)
);
CREATE INDEX ON query_results (query_id, rank) WHERE in_dataset;
```

---

## 5. API

| Method | Path | Mô tả |
|---|---|---|
| `POST` | `/search` | `{query, filters?}` → `202 {query_id}` (hoặc `200` nếu cache hit) |
| `GET` | `/search/{id}/events` | SSE: `planning → crawling{source,count} → indexing → ready` |
| `GET` | `/search/{id}/papers?page=&sort=` | Danh sách bài (phân trang) |
| `GET` | `/search/{id}/stats` | Thống kê dựng sẵn |
| `GET` | `/search/{id}/dataset?format=parquet\|csv\|jsonl&version=` | Tải dataset (mặc định version mới nhất, hoặc cố định `version=N` theo S2) |
| `GET` | `/search/{id}/versions` | Danh sách các snapshot dataset (`version_num`, `paper_count`, `sha256_manifest`) |
| `POST` | `/queries/{id}/watch` | Lưu query để theo dõi định kỳ (`{interval_hours: 168}`), trả trạng thái watch |
| `GET` | `/watches` | Danh sách query đang theo dõi + số bài mới phát hiện ở lần chạy gần nhất |
| `POST` | `/watches/{id}/run` | Kích hoạt chạy kiểm tra bài mới ngay lập tức |
| `POST` | `/ask` | `{query_id, question, version?}` → câu trả lời + citations (stream) |
| `GET` | `/stats/cost` | Thống kê token & chi phí USD theo ngày, model, operation, và từng query (S3) |
| `GET` | `/eval/recall` | Báo cáo kết quả Recall@K / nDCG@K mới nhất so với baseline (S1) |
| `GET` | `/healthz`, `/readyz` | Health check (DB, worker, nguồn) |

Không có auth (D2) — API chỉ lắng nghe trên `127.0.0.1`. `/search` chấp nhận `max_papers` ≤ 10 000 (mặc định 10 000).

UI MVP: **FastAPI + Jinja2 + HTMX** (không cần build Node → tiết kiệm thời gian & dung lượng). Nâng cấp Next.js sau nếu cần.

---

## 6. Tech stack

| Lớp | Lựa chọn | Lý do |
|---|---|---|
| Ngôn ngữ / pkg | Python 3.12, `uv` | Hệ sinh thái NLP/data tốt; `uv` cài nhanh, lockfile chuẩn |
| API | FastAPI, Pydantic v2 | Async, schema rõ ràng, SSE |
| HTTP | httpx (HTTP/2) + tenacity + aiolimiter | Async, retry, rate-limit từng nguồn |
| DB | PostgreSQL 16 + pgvector ≥ 0.8 (halfvec, iterative HNSW scan) | **Một DB** cho metadata + FTS + vector + queue → ít service |
| ORM / migrate | SQLAlchemy 2 (async, asyncpg), Alembic | Chuẩn, typed |
| Queue | procrastinate (chạy trên Postgres) | Không cần Redis |
| Embedding / rerank | fastembed (ONNX) | Không torch, CPU-friendly, image nhỏ |
| LLM | **Gemini** (Flash: planner, Pro: answer) qua LiteLLM | Structured output, context dài, context caching; vẫn đổi được provider bằng env |
| Gom cụm | numpy k-means (tự viết, ~30 dòng) | Không cần thêm scikit-learn |
| Data export | polars + pyarrow | Nhanh, Parquet zstd |
| Logging | structlog (JSON) | Dễ grep, có `query_id` |
| Test | pytest, pytest-asyncio, respx, testcontainers/compose | Mock HTTP, DB thật cho integration |
| Quality | ruff, mypy | Nhanh, chặt |
| Deploy | Docker Compose (`db`, `api`, `worker`) | Đơn giản, một máy là chạy |

---

## 7. Cấu trúc thư mục

```
arxivLM/
├── CLAUDE.md                  # 1 dòng: @docs/AGENTS.md
├── AGENTS.md -> docs/AGENTS.md  # symlink cho tool khác Claude
├── .claude/
│   ├── settings.json          # permissions + hooks (xem docs/AGENTS.md, Appendix)
│   └── agents/                # copy từ docs/agents/
├── docs/
│   ├── AGENTS.md (luật duy nhất cho agent)  ARCHITECTURE.md
│   ├── agents/   supervisor.md coder.md network-admin.md tester.md
│   └── tasks/    BOARD.md  T-001.md ...
├── src/arxivlm/
│   ├── core/  sources/  pipeline/  search/  llm/  db/  export/  eval/  api/  worker/
├── scripts/                   # check_scope.py (A1), worktree.py (A3), record_fixtures.py (A4), check_recall.py (S1)
├── benchmarks/                # recall_queries.json, baseline.json (S1)
├── migrations/                # Alembic
├── tests/  unit/ integration/ e2e/ fixtures/ (recorded real payloads + MANIFEST.json, A4)
├── .worktrees/                # git-ignored: worktree riêng cho từng agent song song (A3)
├── infra/  Dockerfile docker-compose.yml .env.example
├── data/                      # git-ignored: exports, model cache
└── pyproject.toml  uv.lock
```

---

## 8. Triển khai & tài nguyên

- `docker compose` gồm: `db` (image `pgvector/pgvector:pg16`, pgvector ≥ 0.8), `api`, `worker` (1 process). Network nội bộ; chỉ `api` publish port và chỉ trên `127.0.0.1:8000` (single-user, D2).
- Biến môi trường chính (`.env`): `GEMINI_API_KEY`, `ARXIVLM_LLM_PLANNER_MODEL`, `ARXIVLM_LLM_ANSWER_MODEL`, `ARXIVLM_CONTACT_EMAIL`, `ARXIVLM_MAX_PAPERS=10000`, `ARXIVLM_CRAWL_BUDGET_FACTOR=1.5`, `ARXIVLM_RAG_TOP_K=150`, `ARXIVLM_LLM_MAX_TOKENS_PER_QUERY=200000`, `ARXIVLM_LLM_MAX_COST_USD_PER_QUERY=0.50`, `ARXIVLM_LLM_DAILY_BUDGET_USD=5.00`, tuỳ chọn `OPENALEX_API_KEY`, `S2_API_KEY`, `NCBI_API_KEY`.
- Volume: `pgdata`, `model_cache` (cache model ONNX dùng chung api/worker).
- Ước lượng dung lượng: ~3–4 KB/bài (metadata + abstract nén lz4 + halfvec 768 B + index) → **1 triệu bài ≈ 4–5 GB**.
- Máy dev tối thiểu: 4 vCPU, 8 GB RAM, không cần GPU.

---

## 9. Tối ưu thời gian & không gian

| Kỹ thuật | Tác dụng |
|---|---|
| Local-first + cache plan + TTL theo fingerprint | Query lặp lại trả về < 1 s, không crawl lại |
| Incremental crawl theo `last_crawled_at` | Chỉ lấy bài mới |
| Fan-out async, rate-limiter riêng từng nguồn | Nguồn chậm (arXiv) không chặn nguồn nhanh |
| Điều kiện dừng theo độ liên quan | Không phân trang vô ích |
| Chỉ embed bài mới/đổi (`content_hash`) | Giảm CPU |
| `halfvec` + lz4 TOAST + không lưu raw payload | Giảm ~50% dung lượng vector, giảm I/O |
| fastembed thay torch | Image nhỏ hơn vài GB, khởi động nhanh |
| Một Postgres cho tất cả | Ít service vận hành, ít RAM |
| Export Parquet zstd + TTL dọn file | Tiết kiệm đĩa |

---

## 10. Observability & xử lý lỗi
- Log JSON với `query_id`, `source`, `page`, `latency_ms`, `status`.
- Bảng `crawl_jobs` lưu trạng thái + `cursor` → job **resume** được sau crash.
- Metrics (Prometheus, M6): request/nguồn, tỉ lệ 429, thời gian crawl, cache hit rate, số bài/ query.
- Một nguồn lỗi → các nguồn khác vẫn chạy; kết quả đánh dấu `partial: true` + danh sách nguồn lỗi.

## 11. Bảo mật & tuân thủ
- Chỉ dùng **API chính thức**, tuân thủ ToS & rate limit; User-Agent có email liên hệ.
- Secrets qua `.env` (không commit); `.env.example` liệt kê biến.
- Single-user, không auth → **không được** expose API ra ngoài `127.0.0.1`; muốn truy cập từ xa thì dùng SSH tunnel.
- Tool LLM chỉ là hàm có tham số kiểm soát — không text-to-SQL tự do; input user được escape khi build query nguồn.
- Lưu ý bản quyền abstract: dataset dùng cho nghiên cứu/nội bộ; ghi nguồn + license (OpenAlex/Crossref có trường license nếu có).

---

## 12. Roadmap

| Mốc | Nội dung | Kết quả kiểm chứng |
|---|---|---|
| **M0** | Scaffold: uv, ruff, mypy, pytest, compose db, Alembic, `check_scope.py` (A1), `worktree.py` (A3), ghi fixture thật (A4) | `pytest` xanh, `docker compose up db` OK, fixtures có `MANIFEST.json` |
| **M1** | Adapter arXiv + normalize + bảng `papers` + FTS | Search keyword trả về bài từ arXiv |
| **M2** | Embedding + pgvector + hybrid RRF + bộ đo Recall S1 (`benchmarks/`) | Query ngữ nghĩa (kể cả tiếng Việt) đúng; `check_recall.py` pass |
| **M3** | OpenAlex, Crossref, S2, PubMed + dedup/merge + worker queue + Dataset Versioning (S2) | 1 query → dataset đa nguồn, không trùng, có `sha256_manifest` |
| **M4** | Planner LLM + coverage check + incremental crawl + Watch queries (S2) + Cost guardrails (S3) | Query lặp lại không crawl lại; watch báo bài mới; vượt trần USD bị chặn |
| **M5** | Stats + export + `/ask` RAG + tool calling + `/stats/cost` | Hỏi "bao nhiêu bài mỗi năm" → số khớp SQL |
| **M6** | UI HTMX, SSE, rerank, metrics, hardening + live demo | Demo thực tế end-to-end |

## 13. Rủi ro & câu hỏi mở
- **"Đủ tất cả bài liên quan"** không thể đảm bảo tuyệt đối → đo recall bằng bộ query mẫu có ground truth (vd. từ systematic review) và theo dõi theo thời gian.
- Abstract thiếu ở Crossref/một số publisher → bù từ OpenAlex/S2/PubMed.
- Chính sách API (OpenAlex key, S2 key) có thể thay đổi → cấu hình hoá, network-admin kiểm tra định kỳ.
- Quota/giá Gemini API và tên model thay đổi theo thời gian → tên model để trong env, không hard-code; unit test luôn mock LLM.
- Query rất rộng (vd. "deep learning") sẽ chạm trần 10 000 bài → dataset là *top 10 000 liên quan nhất*, không phải toàn bộ; UI hiển thị cảnh báo `truncated: true` kèm ước lượng tổng số kết quả mà các nguồn báo về và gợi ý thu hẹp query / thêm filter năm.
