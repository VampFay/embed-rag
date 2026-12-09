# EmbedRAG — Production-Ready Website AI Chatbot MVP

[![CI Test Suite](https://github.com/VampFay/embed-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/VampFay/embed-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.119+-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Supabase](https://img.shields.io/badge/Supabase-pgvector-3ECF8E?style=flat&logo=supabase&logoColor=white)](https://supabase.com)
[![OpenAI](https://img.shields.io/badge/OpenAI-gpt--4o--mini-412991?style=flat&logo=openai&logoColor=white)](https://openai.com)
[![Tests](https://img.shields.io/badge/Tests-14%2F14%20Passing-brightgreen.svg)](#automated-testing)

A drop-in website support widget with a **FastAPI real-time streaming backend (SSE)**, **Supabase `pgvector` HNSW semantic retrieval**, and **exact token cost & latency telemetry**.

Engineered as a client-ready, enterprise-grade RAG solution designed to replace generic "chat with a PDF" demos with an authentic, production-grade website assistant.

---

## ⚡ 3 High-Impact Features

| Feature | Technical Implementation | Business & Production Value |
|---|---|---|
| **1. Token & Latency Telemetry** | Captures exact prompt and completion tokens via `stream_options={"include_usage": True}` on `gpt-4o-mini`, logging `tokens_used` and `latency_ms` to PostgreSQL on every turn. | Eliminates fears of runaway OpenAI bills by tracking exact cost-per-turn out of the box. |
| **2. Grounded Source Citations** | Filters retrieved context chunks using HNSW cosine similarity, deduplicates source URLs, and streams clickable citation badges beneath replies. | Guarantees zero hallucinations and provides visitors with transparent, verifiable sources. |
| **3. Drop-In Floating Widget** | Zero-dependency Vanilla JS (`widget.js`) with responsive drawer styling, session continuity via `localStorage`, and real-time SSE stream decoding. | Proves seamless drop-in integration into any existing SaaS site, Webflow, Shopify, or WordPress. |

---

## 🏗️ Architecture & Data Flow

```mermaid
flowchart LR
    A[Embeddable Widget] --> B[FastAPI SSE Stream]
    B --> C[Supabase pgvector HNSW Retrieval]
    C --> D[LLM Response + Token/Latency Telemetry]
```

```mermaid
sequenceDiagram
    autonumber
    actor Visitor as Website Visitor
    participant Widget as Floating Widget (widget.js)
    participant FastAPI as FastAPI Backend (SlowAPI)
    participant OpenAI as OpenAI API
    participant Supabase as Supabase (pgvector)

    Visitor->>Widget: Asks question ("What are your pricing tiers?")
    Widget->>FastAPI: POST /api/v1/chat (SSE Stream request)
    Note over FastAPI: SlowAPI enforces 20 req/min/IP
    FastAPI->>Supabase: Log user message in chat_messages
    FastAPI->>OpenAI: Embed query (text-embedding-3-small)
    OpenAI-->>FastAPI: 1536-dim vector
    FastAPI->>Supabase: RPC match_documents(query_embedding, threshold=0.35)
    Supabase-->>FastAPI: Top 4 matched context chunks (HNSW Cosine)
    FastAPI->>OpenAI: gpt-4o-mini (stream=True, include_usage=True)
    loop SSE Token Streaming
        OpenAI-->>FastAPI: Delta token chunks
        FastAPI-->>Widget: data: {"type": "token", "content": "..."}
        Widget-->>Visitor: Real-time Markdown token rendering
    end
    OpenAI-->>FastAPI: Final usage event (tokens_used)
    FastAPI->>Supabase: Save assistant message + latency_ms + tokens_used
    FastAPI-->>Widget: data: {"type": "meta", "session_id": "...", "sources": [...], "latency_ms": 480, "tokens": 192}
    Widget-->>Visitor: Renders clickable source badges & telemetry
```

---

## 📂 Repository Structure

```text
EmbedRAG/
├── LICENSE                     # MIT License
├── SECURITY.md                 # Security policy, sanitization & SSRF boundaries
├── SPEC.md                     # Master architecture context & API specifications
├── pyproject.toml              # Ruff Python 3.10 target configuration
├── Makefile                    # Developer shortcut commands (run, test, seed, docker)
├── requirements.txt            # Locked Python dependencies
├── pytest.ini                  # Pytest configuration
├── Dockerfile                  # Production container definition (multi-stage)
├── docker-compose.yml          # Containerized local orchestration
├── .env.example                # Environment variable template
├── supabase/
│   └── schema.sql              # pgvector extension, tables, HNSW index & RPC function
├── app/
│   ├── main.py                 # FastAPI application, CORS, rate limiter, static mounts
│   ├── config.py               # Pydantic BaseSettings & env validation
│   ├── models.py               # Pydantic v2 schemas (requests, responses, citations)
│   ├── logger.py               # Structured logging, request IDs & error handlers
│   ├── services/
│   │   ├── database.py         # Supabase client wrapper + thread-safe in-memory fallback
│   │   ├── llm.py              # AsyncOpenAI embeddings & streaming completions
│   │   └── scraper.py          # BeautifulSoup cleaner + tiktoken sliding-window chunker
│   └── routers/
│       ├── chat.py             # POST /api/v1/chat (SSE) & GET /api/v1/sessions/{id}
│       └── ingest.py           # POST /api/v1/ingest (protected with X-API-Key)
├── frontend/
│   ├── index.html              # SaaS landing page with Live Developer Telemetry Monitor
│   ├── widget.js               # Drop-in floating chat widget (Vanilla JS + SSE reader)
│   └── widget.css              # Responsive scoped styling (CSS reset immune)
├── scripts/
│   ├── seed_knowledge.py       # Knowledge base seeding script (10 SaaS FAQs + docs)
│   └── test_chat_stream.py     # Terminal real-time SSE stream tester
└── tests/
    └── test_api.py             # Automated test suite (14 tests verifying all core paths)
```

---

## 🚀 Quickstart Guide

### 1. Clone & Set Up Virtual Environment

```bash
git clone https://github.com/VampFay/embed-rag.git
cd embed-rag

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env`:

```bash
cp .env.example .env
```

```env
# OpenAI Configuration
OPENAI_API_KEY=sk-proj-your-openai-api-key-here
EMBEDDING_MODEL=text-embedding-3-small
CHAT_MODEL=gpt-4o-mini

# Supabase pgvector Configuration
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_ROLE_KEY=your-supabase-service-role-key-here

# Security & Server
ADMIN_API_KEY=demo-secret-key-2026
ALLOWED_ORIGINS=*
PORT=8000
```

> **Zero-Config Local Simulation**: If Supabase or OpenAI credentials are not configured, EmbedRAG automatically switches to an in-memory thread-safe vector fallback with deterministic pseudo-embeddings and simulated SaaS knowledge replies. You can run, test, and evaluate the entire UI without spending API credits.

### 3. Deploy Supabase pgvector Schema (For Production)

1. Open your **Supabase Dashboard** -> **SQL Editor**.
2. Run the script in [`supabase/schema.sql`](supabase/schema.sql).
3. This creates:
   - The `vector` PostgreSQL extension.
   - `documents` table with HNSW index (`vector_cosine_ops`).
   - `chat_sessions` and `chat_messages` tables with query indexes.
   - The `match_documents` RPC stored procedure.

### 4. Seed the Knowledge Base

Index 10 pre-packaged SaaS FAQ items and core architectural documentation:

```bash
make seed
# Or: python -m scripts.seed_knowledge
```

### 5. Launch the Server

```bash
make run
# Or: uvicorn app.main:app --reload --port 8000
```

- **Interactive Landing Page & Widget**: [http://localhost:8000](http://localhost:8000)
- **FastAPI Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc API Documentation**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## 🧪 Automated Testing

The project includes an end-to-end pytest suite covering health checks, rate limiting, authentication, input validation, SSE stream decoding, guardrail fallbacks, and multi-session concurrency:

```bash
make test
# Or: pytest -v
```

```text
tests/test_api.py::test_health_check PASSED                              [  7%]
tests/test_api.py::test_static_files_and_landing_page PASSED             [ 14%]
tests/test_api.py::test_ingest_unauthorized PASSED                       [ 21%]
tests/test_api.py::test_ingest_authorized PASSED                         [ 28%]
tests/test_api.py::test_chat_input_validation PASSED                     [ 35%]
tests/test_api.py::test_chat_stream_and_session_continuity PASSED        [ 42%]
tests/test_api.py::test_guardrail_fallback_on_unrelated_query PASSED     [ 50%]
tests/test_api.py::test_friendly_greeting_handling PASSED                [ 57%]
tests/test_api.py::test_batch_embedding_generation PASSED                [ 64%]
tests/test_api.py::test_openapi_and_docs_endpoints PASSED                [ 71%]
tests/test_api.py::test_ingest_empty_payload PASSED                      [ 78%]
tests/test_api.py::test_ingest_with_mocked_urls PASSED                   [ 85%]
tests/test_api.py::test_concurrent_chat_sessions PASSED                  [ 92%]
tests/test_api.py::test_database_invalid_supabase_url_falls_back PASSED  [100%]
============================== 14 passed in 8.20s ==============================
```

---

## 🖥️ Terminal SSE Stream Tester

Test real-time token streaming directly in your terminal:

```bash
python -m scripts.test_chat_stream "What are your pricing tiers?"
```

---

## 🔌 API Endpoints & Usage

### 1. Stream Chat Completion (SSE)

`POST /api/v1/chat`

```bash
curl -N -X POST "http://localhost:8000/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What are your pricing tiers?",
    "visitor_id": "visitor_007"
  }'
```

**Stream Response Format:**
```text
data: {"type": "token", "content": "We offer"}
data: {"type": "token", "content": " two"}
data: {"type": "token", "content": " primary plans: Starter ($29/mo) and Pro ($99/mo)..."}
data: {"type": "meta", "session_id": "8fa3c408-...", "sources": [{"title": "Pricing & Subscription Tiers", "url": "https://acmecloud.ai/pricing"}], "latency_ms": 482, "tokens": 194}
```

### 2. Ingest URLs and Structured FAQs (Protected)

`POST /api/v1/ingest`

Requires `X-API-Key` authentication header:

```bash
curl -X POST "http://localhost:8000/api/v1/ingest" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: demo-secret-key-2026" \
  -d '{
    "urls": ["https://fastapi.tiangolo.com/tutorial/first-steps/"],
    "faqs": [
      {
        "question": "What is the return window?",
        "answer": "We offer a 14-day no-questions-asked money-back guarantee.",
        "url": "https://acmecloud.ai/refund-policy",
        "title": "Refund Policy"
      }
    ]
  }'
```

### 3. Session History Retrieval

`GET /api/v1/sessions/{session_id}`

```bash
curl -X GET "http://localhost:8000/api/v1/sessions/<SESSION_UUID>"
```

---

## 📦 Docker & Production Deployment

### Build & Run via Docker
```bash
make docker-build
make docker-run
```

### Container Health Probes
The container features a dynamic healthcheck configured for cloud platforms (Render, Railway, Fly.io, ECS, GCP):
```dockerfile
HEALTHCHECK --interval=30s --timeout=5s --start-period=5s --retries=3 \
    CMD sh -c "curl -f http://localhost:\${PORT:-8000}/health || exit 1"
```

---

## 📄 License

This project is licensed under the [MIT License](LICENSE) (`Copyright (c) 2026 Fayaz Saju`).

For vulnerability reporting and security documentation, see [`SECURITY.md`](SECURITY.md).
