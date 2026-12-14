# Sách hướng dẫn sử dụng `arxivLM`

> Search engine thống kê báo khoa học theo truy vấn, tự động crawl đa nguồn, khử trùng lặp, lưu trữ hybrid (FTS + vector `halfvec`), xuất dataset có phiên bản (`Parquet/CSV/JSONL`) và hỏi đáp RAG có trích dẫn.

---

## Mục lục
1. [Cài đặt & Khởi động nhanh (5 phút)](#1-cài-đặt--khởi-động-nhanh)
2. [Dùng `arxivLM` với AI trên Harness (như Antigravity, Claude Code, Gemini CLI)](#2-dùng-arxivlm-với-ai-trên-harness-antigravity--claude-code)
3. [Các cách / biến thể sử dụng `arxivLM`](#3-các-cách--biến-thể-sử-dụng-arxivlm)
4. [Tham chiếu API & Biến môi trường](#4-tham-chiếu-api--biến-môi-trường)
5. [Xử lý sự cố thường gặp](#5-xử-lý-sự-cố-thường-gặp)

---

## 1. Cài đặt & Khởi động nhanh

### 1.1 Chuẩn bị cấu hình (`.env`)
```bash
cd /home/tnd/arxivLM
cp infra/.env.example .env
```
Mở `.env` và điền tối thiểu:
- `ARXIVLM_CONTACT_EMAIL=email_cua_ban@domain.com` *(để gửi User-Agent lịch sự cho OpenAlex & Crossref theo polite pool).*
- `GEMINI_API_KEY=...` *(bắt buộc nếu muốn dùng Gemini Flash lập kế hoạch query và Gemini Pro trả lời RAG; nếu chưa điền, hệ thống vẫn chạy được ở chế độ dự phòng bằng từ điển Vi→En + thống kê SQL + gom cụm chủ đề).*
- *(Tuỳ chọn)* `OPENALEX_API_KEY`, `S2_API_KEY`, `NCBI_API_KEY` để tăng giới hạn tốc độ khi crawl lớn (tối đa 10 000 bài/query).

### 1.2 Khởi động Database & Migrate (lần đầu)
```bash
docker compose -f infra/docker-compose.yml up -d db
uv run alembic upgrade head
```

### 1.3 Chạy Web UI & API
```bash
uv run uvicorn arxivlm.api.main:app --host 127.0.0.1 --port 8000
```
Mở trình duyệt tại: **`http://127.0.0.1:8000`** *(mặc định chỉ lắng nghe nội bộ `127.0.0.1` theo quyết định single-user D2)*.

---

## 2. Dùng `arxivLM` với AI trên Harness (Antigravity / Claude Code)

**Câu trả lời ngắn gọn: CÓ — AI trên harness hoàn toàn nạp được lệnh và điều khiển trực tiếp `arxivLM`.**

Trên các harness có khả năng chạy lệnh terminal (như Antigravity, Claude Code, Gemini CLI), AI có thể tương tác với `arxivLM` theo **3 cách**:

### Cách A — AI gọi trực tiếp qua Terminal (`curl` / Python) *(nhanh nhất, dùng được ngay)*
Khi bạn chạy server (`uvicorn`) ở một terminal (hoặc chạy qua `docker compose`), chỉ cần nhắn AI trên Antigravity một câu tự nhiên, ví dụ:
> *"Hãy dùng arxivLM ở `http://127.0.0.1:8000` tìm tối đa 500 bài về 'Graph Neural Networks for Drug Discovery', chờ crawl xong rồi xuất cho tôi file Parquet và tóm tắt xu hướng theo năm."*

AI sẽ tự chạy các lệnh `curl` hoặc Python gọi `POST /search`, lấy `GET /search/{id}/stats`, tải `/dataset?format=parquet`, hoặc hỏi `POST /ask`.

### Cách B — Kết hợp thông minh: **`arxivLM` làm động cơ dữ liệu + AI trên Harness làm não phân tích** *(tiết kiệm `GEMINI_API_KEY`)*
Nếu bạn đang trả phí/dùng model mạnh ngay trên Antigravity và **không muốn tốn thêm quota `GEMINI_API_KEY`** cho bước hỏi đáp:
1. Để `arxivLM` lo phần nặng: tìm kiếm đa nguồn (arXiv, OpenAlex, Crossref, Semantic Scholar, PubMed), khử trùng lặp, tính thống kê SQL (`by_year`, `top_venues`, `top_authors`, `top_cited_papers`) và phân cụm chủ đề (`topic_clusters`).
2. Yêu cầu AI trên harness đọc thẳng JSON từ `GET /search/{id}/stats` và `GET /search/{id}/papers` (hoặc đọc file `data/exports/*.jsonl` / `.parquet` bằng `polars`), rồi tổng hợp câu trả lời bằng chính model của harness!

### Cách C — Biến `arxivLM` thành Skill cố định cho Antigravity
Để AI **luôn tự động biết cách dùng `arxivLM`** trong mọi cuộc hội thoại mới mà không cần nhắc lại URL hay endpoint, bạn có thể tạo một file skill tại `~/.gemini/antigravity/skills/arxivlm/SKILL.md` (hoặc trong `.agent/skills/arxivlm/SKILL.md` của workspace):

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

> **Lưu ý:** Nếu bạn muốn AI trên Antigravity mở thẳng giao diện web để xem bảng biểu trực quan, chỉ cần nói *"mở `http://127.0.0.1:8000` trên trình duyệt và tìm..."* — Antigravity sẽ tự gọi `browser` subagent.

---

## 3. Các cách / biến thể sử dụng `arxivLM`

### Biến thể 1: Giao diện Web HTMX (Interactive Research Workspace)
Phù hợp cho người dùng thao tác trực quan:
1. Chạy `uv run uvicorn arxivlm.api.main:app --host 127.0.0.1 --port 8000`.
2. Vào `http://127.0.0.1:8000`, nhập truy vấn (tiếng Việt hoặc tiếng Anh), chọn lọc năm (`year_from`, `year_to`) và giới hạn bài (`max_papers` ≤ 10 000).
3. Theo dõi tiến độ crawl từng nguồn live qua SSE, xem biểu đồ/bảng thống kê năm, tạp chí, 6 cụm chủ đề, tải dataset (`.parquet`, `.csv`, `.jsonl`), bật theo dõi định kỳ (`Watch`) và đặt câu hỏi ở khung RAG Q&A.

### Biến thể 2: Chạy trọn bộ bằng Docker Compose (Always-On / Background)
Phù hợp khi muốn chạy ngầm cả `db` + `api` + `worker` trong container cô lập:
```bash
cp infra/.env.example infra/.env   # điền GEMINI_API_KEY & ARXIVLM_CONTACT_EMAIL
docker compose -f infra/docker-compose.yml up -d --build
docker compose -f infra/docker-compose.yml logs -f api worker
```
API vẫn chỉ mở tại `127.0.0.1:8000`. Nếu cần truy cập từ máy khác, dùng SSH tunnel:
```bash
ssh -N -L 8000:127.0.0.1:8000 user@server-cua-ban
```

### Biến thể 3: Gọi REST API thuần (`curl` / Script tự động)
**Tìm kiếm đồng bộ (`wait: true`, trả kết quả ngay khi xong):**
```bash
curl -s -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "Xu hướng nghiên cứu học máy hiện nay", "filters": {"year_from": 2022}, "max_papers": 1000, "wait": true}' | jq .
```

**Tìm kiếm bất đồng bộ + theo dõi SSE stream (`wait: false`):**
```bash
QID=$(curl -s -X POST http://127.0.0.1:8000/search \
  -H "Content-Type: application/json" \
  -d '{"query": "retrieval augmented generation medical QA", "max_papers": 2000}' | jq -r '.query_id')

curl -N "http://127.0.0.1:8000/search/$QID/events"
```

**Hỏi đáp RAG có trích dẫn & xuất dataset:**
```bash
curl -s -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d "{\"query_id\": \"$QID\", \"question\": \"Các hướng nghiên cứu chính và bài báo trích dẫn cao nhất?\"}" | jq .

curl -s -o dataset.parquet "http://127.0.0.1:8000/search/$QID/dataset?format=parquet"
```

### Biến thể 4: Đọc & phân tích sâu Dataset bằng Python / Polars / Jupyter
Mỗi dataset xuất ra (mặc định Parquet nén `zstd`) có thể nạp ngay vào Python để thống kê tuỳ biến, vẽ biểu đồ hoặc lọc lại:
```python
import polars as pl

df = pl.read_parquet("data/exports/demo_ml_trends.parquet")
print(df.shape)
print(df.select(["rank", "first_published", "venue", "citation_count", "title"]).head(10))

# Lọc các bài trên tạp chí uy tín có > 100 trích dẫn từ 2023 trở lại đây
top_recent = df.filter(
    (pl.col("first_published") >= pl.date(2023, 1, 1)) & (pl.col("citation_count") >= 100)
).sort("citation_count", descending=True)
```

### Biến thể 5: Dùng Model Local hoàn toàn Offline (Ollama) hoặc Provider khác (OpenAI / Claude)
Nhờ tích hợp **LiteLLM**, bạn có thể đổi model lập kế hoạch và trả lời chỉ bằng cách sửa `.env` (không sửa code). Ví dụ dùng **Ollama** chạy trên máy local (phát hiện máy bạn đang có sẵn `qwen2.5:3b`):
```env
ARXIVLM_LLM_PLANNER_MODEL=ollama/qwen2.5:3b
ARXIVLM_LLM_ANSWER_MODEL=ollama/qwen2.5:3b
```
Hoặc dùng Claude / OpenAI:
```env
ARXIVLM_LLM_PLANNER_MODEL=anthropic/claude-3-5-haiku-latest
ARXIVLM_LLM_ANSWER_MODEL=anthropic/claude-3-7-sonnet-latest
ANTHROPIC_API_KEY=...
```

### Biến thể 6: Theo dõi lĩnh vực nghiên cứu định kỳ (Watch Queries & Dataset Versioning — S2)
Biến truy vấn thành "bản tin khoa học tự động" hằng tuần, đồng thời đóng băng các phiên bản dataset (`v1`, `v2`, ...) để tái lập nghiên cứu:
```bash
# 1. Đăng ký theo dõi mỗi 168 giờ (7 ngày)
curl -s -X POST "http://127.0.0.1:8000/queries/$QID/watch" \
  -H "Content-Type: application/json" -d '{"interval_hours": 168}'

# 2. Chạy kiểm tra bài mới thủ công qua API hoặc CLI worker
curl -s -X POST "http://127.0.0.1:8000/watches/1/run"
uv run python -m arxivlm.worker --watch-due     # chạy 1 lần rồi thoát (hợp với cron)
uv run python -m arxivlm.worker --poll-interval 60  # chạy vòng lặp nền liên tục

# 3. Tải đúng phiên bản cũ v1 dù hệ thống đã cập nhật lên v2
curl -s -o v1.jsonl "http://127.0.0.1:8000/search/$QID/dataset?format=jsonl&version=1"
```

### Biến thể 7: Kiểm soát ngân sách & Đo chất lượng Recall (S1 & S3)
- **Xem chi phí token & USD theo ngày / model / operation (S3):**
  ```bash
  curl -s http://127.0.0.1:8000/stats/cost | jq .
  ```
- **Chạy cổng kiểm thử chất lượng truy hồi (S1 — 20 query chuẩn):**
  ```bash
  uv run python scripts/check_recall.py
  curl -s http://127.0.0.1:8000/eval/recall | jq .
  ```

---

## 4. Tham chiếu API & Biến môi trường

| Endpoint | Phương thức | Chức năng |
|---|---|---|
| `/` | `GET` | Giao diện Web HTMX |
| `/healthz`, `/readyz` | `GET` | Kiểm tra tiến trình & kết nối PostgreSQL |
| `/search` | `POST` | Lập kế hoạch & tìm kiếm (`wait=true` đồng bộ, `wait=false` trả `202` + SSE) |
| `/search/{id}` | `GET` | Trạng thái & tiến độ từng nguồn |
| `/search/{id}/events` | `GET` | Luồng SSE (`planning → crawling → indexing → ready`) |
| `/search/{id}/papers` | `GET` | Danh sách bài phân trang (`?page=1&page_size=20&sort=rank\|year\|citations`) |
| `/search/{id}/stats` | `GET` | Thống kê SQL (`by_year`, `top_venues`, `top_authors`, `sources`, `top_cited_papers`, `topic_clusters`) |
| `/search/{id}/versions` | `GET` | Danh sách các snapshot dataset bất biến (`sha256_manifest`) |
| `/search/{id}/dataset` | `GET` | Tải dataset (`?format=parquet\|csv\|jsonl&version=`) |
| `/queries/{id}/watch` | `POST` | Lưu query theo dõi định kỳ (`interval_hours`) |
| `/watches`, `/watches/{id}/run` | `GET` / `POST` | Danh sách watch & kích hoạt incremental crawl ngay |
| `/ask` | `POST` | Hỏi đáp RAG có trích dẫn `[n]` + công cụ thống kê (`stream=true` để stream SSE) |
| `/stats/cost` | `GET` | Báo cáo token, cached tokens và chi phí USD (S3) |
| `/eval/recall` | `GET` | Báo cáo Recall@10/20, MRR, nDCG@10 (S1) |

Danh sách đầy đủ toàn bộ biến môi trường xem trong [infra/.env.example](file:///home/tnd/arxivLM/infra/.env.example).

---

## 5. Xử lý sự cố thường gặp

- **`/readyz` báo lỗi kết nối DB:** Chạy `docker compose -f infra/docker-compose.yml up -d db && uv run alembic upgrade head`.
- **Nguồn Semantic Scholar báo 429 khi crawl lớn:** Bình thường nếu không có `S2_API_KEY`; `ScholarlyHttpClient` tự động backoff và retry, đồng thời các nguồn khác (arXiv, OpenAlex, Crossref, PubMed) vẫn chạy song song và chia lại ngân sách nếu cần. Điền `S2_API_KEY` vào `.env` nếu bạn crawl thường xuyên.
- **`/ask` báo HTTP 429 `budget_exceeded`:** Đã chạm trần `ARXIVLM_LLM_MAX_COST_USD_PER_QUERY` (mặc định `$0.50`) hoặc `ARXIVLM_LLM_DAILY_BUDGET_USD` (mặc định `$5.00`). Kiểm tra tại `GET /stats/cost` và điều chỉnh trong `.env` nếu cần.
- **`/ask` trả về nhãn `[chế độ fallback khi thiếu GEMINI_API_KEY]`:** Bạn chưa điền `GEMINI_API_KEY` trong `.env` (hoặc chưa khởi động lại `uvicorn` sau khi sửa `.env`).
