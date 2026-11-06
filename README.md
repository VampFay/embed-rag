# EmbedRAG — Production-Ready Website AI Chatbot MVP

[![FastAPI](https://img.shields.io/badge/FastAPI-0.119+-009688?style=flat&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Supabase](https://img.shields.io/badge/Supabase-pgvector-3ECF8E?style=flat&logo=supabase&logoColor=white)](https://supabase.com)
[![OpenAI](https://img.shields.io/badge/OpenAI-gpt--4o--mini-412991?style=flat&logo=openai&logoColor=white)](https://openai.com)
[![License](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A drop-in website support widget with a **FastAPI real-time streaming backend (SSE)**, **Supabase `pgvector` HNSW retrieval**, and **exact token cost & latency telemetry**.

Built specifically to showcase modern, cost-conscious, enterprise-grade RAG engineering instead of toy PDF demos.

---

## ⚡ 3 High-Impact Features That Win Clients

| Feature | Technical Implementation | Why It Matters To Founders |
|---|---|---|
| **1. Token & Latency Telemetry** | Captures exact prompt/completion tokens using `stream_options={"include_usage": True}` and records end-to-end `latency_ms` inside Supabase `chat_messages`. | Eliminates fears of runaway OpenAI bills by tracking cost-per-turn out-of-the-box. |
| **2. Grounded Source Citations** | Extracts cosine-matched chunk URLs and streams verified citation badges directly beneath replies. | Proves zero-hallucination guardrails and provides instant user verifiability. |
| **3. Drop-in Floating Widget** | Vanilla JS (`widget.js`) with responsive drawer styling, session continuity via `localStorage`, and real-time SSE stream decoding. | Proves seamless integration into existing SaaS marketing sites, Webflow, or Shopify. |

---

## 🏗️ Architecture & Data Flow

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
├── SPEC.md                     # Master architecture context & API contracts
├── requirements.txt            # Python dependencies
├── pytest.ini                  # Pytest configuration
├── Dockerfile                  # Production container definition
├── .env.example                # Environment variable template
├── supabase/
│   └── schema.sql              # pgvector extension, tables, HNSW index & RPC
├── app/
│   ├── main.py                 # FastAPI app, CORS, rate limiter, static mount
│   ├── config.py               # Pydantic BaseSettings & env validation
│   ├── models.py               # Pydantic v2 schemas
│   ├── logger.py               # Structured logging, request IDs & error handlers
│   ├── services/
│   │   ├── database.py         # Supabase client wrapper + resilient in-memory fallback
│   │   ├── llm.py              # AsyncOpenAI embeddings & streaming completion
│   │   └── scraper.py          # BeautifulSoup cleaner + tiktoken sliding-window chunker
│   └── routers/
│       ├── chat.py             # POST /api/v1/chat (SSE) & GET /api/v1/sessions/{id}
│       └── ingest.py           # POST /api/v1/ingest (protected with X-API-Key)
├── frontend/
│   ├── index.html              # SaaS landing page with Developer Telemetry Panel
│   ├── widget.js               # Drop-in floating chat widget (Vanilla JS + SSE reader)
│   └── widget.css              # Responsive scoped styling (mobile drawer + desktop card)
├── scripts/
│   └── seed_knowledge.py       # Knowledge base seeding script (10 SaaS FAQs + docs)
└── tests/
    └── test_api.py             # Pytest suite (health, auth, validation, streaming, fallback)
```

---

## 🚀 Quickstart Guide

### 1. Clone & Set Up Virtual Environment

```bash
git clone https://github.com/your-username/embed-rag-mvp.git
cd embed-rag-mvp

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Configure Environment Variables

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

```env
OPENAI_API_KEY=sk-proj-...
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_ROLE_KEY=eyJ...
ADMIN_API_KEY=demo-secret-key-2026
ALLOWED_ORIGINS=*
```

> **Note**: EmbedRAG contains a resilient local simulation mode. If credentials are not yet configured, the app runs smoothly with deterministic mock embeddings and grounded fallback replies for instant offline evaluation!

### 3. Deploy Supabase pgvector Schema

1. Open your **Supabase Dashboard** -> **SQL Editor**.
2. Paste and run the contents of [`supabase/schema.sql`](file:///supabase/schema.sql).
3. This creates:
   - The `vector` extension.
   - `documents` table with an HNSW cosine index.
   - `chat_sessions` and `chat_messages` tables.
   - `match_documents` RPC function.

### 4. Seed the Knowledge Base

Populate your vector store with 10 realistic SaaS FAQ items and pre-packaged documentation:

```bash
python -m scripts.seed_knowledge
```

### 5. Launch the Server

```bash
uvicorn app.main:app --reload --port 8000
```

- **Interactive Landing Page & Widget**: [http://localhost:8000](http://localhost:8000)
- **FastAPI Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
- **ReDoc API Reference**: [http://localhost:8000/redoc](http://localhost:8000/redoc)

---

## 🧪 Running Automated Tests

Run the complete test suite verifying health check, auth, input validation, SSE streaming, and guardrail fallbacks:

```bash
pytest -v
```

---

## 🔌 API Endpoints & cURL Examples

### 1. Stream Chat Completion (SSE)

```bash
curl -N -X POST "http://localhost:8000/api/v1/chat" \
  -H "Content-Type: application/json" \
  -d '{
    "message": "What are your pricing tiers?",
    "visitor_id": "test_user_42"
  }'
```

**Stream Output**:
```text
data: {"type": "token", "content": "We offer"}
data: {"type": "token", "content": " two"}
data: {"type": "token", "content": " primary plans: Starter ($29/mo) and Pro ($99/mo)..."}
data: {"type": "meta", "session_id": "18cfc408-...", "sources": [{"title": "Pricing & Subscription Tiers", "url": "https://acmecloud.ai/pricing"}], "latency_ms": 482, "tokens": 194}
```

### 2. Ingest URLs and Structured FAQs (Protected)

```bash
curl -X POST "http://localhost:8000/api/v1/ingest" \
  -H "Content-Type: application/json" \
  -H "X-API-Key: demo-secret-key-2026" \
  -d '{
    "urls": ["https://fastapi.tiangolo.com/tutorial/first-steps/"],
    "faqs": [
      {
        "question": "What is the return window?",
        "answer": "We support 14-day full refunds.",
        "url": "https://acmecloud.ai/refund-policy",
        "title": "Refund Policy"
      }
    ]
  }'
```

### 3. Retrieve Session History

```bash
curl -X GET "http://localhost:8000/api/v1/sessions/<SESSION_UUID>"
```

---

## 📦 Docker & Production Deployment

### Build & Run Locally
```bash
docker build -t embed-rag:latest .
docker run -p 8000:8000 --env-file .env embed-rag:latest
```

### Deploy to Render / Railway / Fly.io
Deploy this repository directly to Render or Railway with a single click. The repository includes:
- Production `Dockerfile` with multi-stage build.
- Built-in `/health` endpoint for container health probes.
- Scoped static file serving for zero-friction single-container hosting.

---

## 📄 License
MIT License. Free to use for commercial and client engagements.

