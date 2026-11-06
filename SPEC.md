# EmbedRAG — System Specification & Architecture Master Context

## 1. Executive Summary & Value Proposition
**EmbedRAG** is a production-ready, low-latency Website AI Chatbot MVP engineered with Python, FastAPI, Supabase `pgvector`, and OpenAI. It is designed as a drop-in customer support and sales acceleration widget that integrates into any website or SaaS landing page via a lightweight vanilla JavaScript tag (`<script src="/static/widget.js"></script>`).

Key differentiators over generic PDF/chat demos:
- **Real-Time Token Streaming (SSE)**: Uses Server-Sent Events (`text/event-stream`) for sub-second time-to-first-token (TTFT).
- **Cost & Latency Telemetry**: Logs exact prompt tokens, completion tokens, total tokens, and end-to-end `latency_ms` to Supabase `chat_messages` on every turn.
- **Source Citations Grounding**: Deduplicates source URLs and matches metadata, streaming citation badges directly below assistant replies to prove RAG validity and prevent hallucinations.
- **Strict Guardrail Fallback**: System prompt enforces answering strictly from retrieved context chunks, falling back to human support routing when context is insufficient.
- **Multi-Turn Session Continuity**: Maintains conversation threads using client-side `session_id` persistence with PostgreSQL foreign key integrity.
- **Enterprise-Ready Infrastructure**: Rate limiting (`slowapi`), protected ingestion endpoints with API key headers, structured JSON logging, and interactive OpenAPI documentation (`/docs`).

---

## 2. Technology Stack & Component Matrix

| Layer | Technology | Version / Spec | Purpose |
|---|---|---|---|
| **API Framework** | FastAPI | `>=0.110.0` | Async ASGI backend, OpenAPI docs, SSE streaming |
| **ASGI Server** | Uvicorn (standard) | `>=0.28.0` | High-performance asynchronous HTTP server |
| **Vector Database** | Supabase PostgreSQL + `pgvector` | HNSW Index | Cosine similarity vector search and conversation persistence |
| **Embedding Model** | OpenAI `text-embedding-3-small` | 1536 dimensions | Low-cost, high-performance semantic embeddings |
| **Generative LLM** | OpenAI `gpt-4o-mini` | `stream=True` | High-speed response generation with usage tracking |
| **Rate Limiter** | `slowapi` (limits) | 20 req/min/IP | Denial-of-service and API abuse prevention |
| **Web Scraper & Chunker** | `BeautifulSoup4` + `tiktoken` | 500 tokens / 50 overlap | Semantic HTML cleaning and sliding-window token chunking |
| **Frontend Widget** | Vanilla JavaScript (ES6) + CSS3 | Zero-dependency | Drop-in floating chat bubble and developer telemetry card |
| **Containerization** | Docker | Python 3.11 slim | Production deployment (Render, Railway, Fly.io, GCP) |

---

## 3. Data Flow Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      Frontend Client                        │
│   Landing Page (index.html) + Floating Widget (widget.js)   │
└──────────────────────────────┬──────────────────────────────┘
                               │
            1. POST /api/v1/chat (JSON payload)
                               ▼
┌─────────────────────────────────────────────────────────────┐
│                  FastAPI Backend Gateway                    │
│   - CORS Verification & Origin Validation                   │
│   - SlowAPI IP Rate Limiter (20 req / min)                  │
│   - Structured Request Logging with X-Request-ID            │
└──────────────┬──────────────────────────────┬───────────────┘
               │                              │
     2. Session & History           3. Semantic Search
               ▼                              ▼
┌──────────────────────────────┐ ┌────────────────────────────┐
│      Supabase Postgres       │ │    OpenAI Embeddings API   │
│ - chat_sessions lookup/upsert│ │    text-embedding-3-small  │
│ - chat_messages (last 6 turns│ │    -> 1536-dim vector      │
└──────────────┬───────────────┘ └────────────┬───────────────┘
               │                              │
               └──────────────┬───────────────┘
                              │
                    4. match_documents RPC
                              ▼
┌─────────────────────────────────────────────────────────────┐
│         Supabase pgvector (HNSW Cosine Similarity)          │
│   Retrieves top 4 chunks with similarity > 0.35             │
└─────────────────────────────┬───────────────────────────────┘
                              │
                    5. Context + History
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                OpenAI Chat Completion API                   │
│   - Model: gpt-4o-mini                                      │
│   - Strict Context-Only System Prompt                       │
│   - stream=True + stream_options={"include_usage": True}    │
└─────────────────────────────┬───────────────────────────────┘
                              │
            6. Server-Sent Events (SSE Stream)
               data: {"type": "token", "content": "..."}
               data: {"type": "meta", "tokens": 142, ...}
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                      Client UI Update                       │
│   - Real-time token markdown rendering                      │
│   - Clickable source citation pills rendered                │
│   - Developer Telemetry Panel metrics updated               │
└─────────────────────────────────────────────────────────────┘
```

---

## 4. Database Schema Specification (`supabase/schema.sql`)

### 4.1 Extensions
- `create extension if not exists vector;`

### 4.2 Tables
1. **`documents`**
   - `id`: `BIGSERIAL PRIMARY KEY`
   - `url`: `TEXT NOT NULL`
   - `title`: `TEXT NOT NULL`
   - `content`: `TEXT NOT NULL`
   - `metadata`: `JSONB DEFAULT '{}'::jsonb`
   - `embedding`: `VECTOR(1536) NOT NULL`
   - `created_at`: `TIMESTAMPTZ DEFAULT NOW()`
   - *Index*: HNSW index on `embedding vector_cosine_ops` (`m = 16, ef_construction = 64`)

2. **`chat_sessions`**
   - `id`: `UUID PRIMARY KEY DEFAULT gen_random_uuid()`
   - `visitor_id`: `TEXT`
   - `metadata`: `JSONB DEFAULT '{}'::jsonb`
   - `created_at`: `TIMESTAMPTZ DEFAULT NOW()`

3. **`chat_messages`**
   - `id`: `BIGSERIAL PRIMARY KEY`
   - `session_id`: `UUID NOT NULL REFERENCES chat_sessions(id) ON DELETE CASCADE`
   - `role`: `TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system'))`
   - `content`: `TEXT NOT NULL`
   - `sources`: `JSONB DEFAULT '[]'::jsonb`
   - `tokens_used`: `INT DEFAULT 0`
   - `latency_ms`: `INT DEFAULT 0`
   - `created_at`: `TIMESTAMPTZ DEFAULT NOW()`
   - *Index*: `CREATE INDEX idx_chat_messages_session ON chat_messages(session_id, created_at ASC);`

### 4.3 Stored Procedure (`match_documents`)
```sql
CREATE OR REPLACE FUNCTION match_documents (
  query_embedding VECTOR(1536),
  match_threshold FLOAT,
  match_count INT
)
RETURNS TABLE (
  id BIGINT,
  url TEXT,
  title TEXT,
  content TEXT,
  similarity FLOAT
)
LANGUAGE plpgsql
AS $$
BEGIN
  RETURN QUERY
  SELECT
    d.id,
    d.url,
    d.title,
    d.content,
    1 - (d.embedding <=> query_embedding) AS similarity
  FROM documents d
  WHERE 1 - (d.embedding <=> query_embedding) > match_threshold
  ORDER BY similarity DESC
  LIMIT match_count;
END;
$$;
```

---

## 5. REST & Streaming API Specifications

### 5.1 Health Check
- `GET /health`
- **Response**: `200 OK`
```json
{
  "status": "healthy",
  "version": "1.0.0",
  "database": "connected",
  "llm_service": "ready"
}
```

### 5.2 Stream Chat Completion
- `POST /api/v1/chat`
- **Headers**: `Content-Type: application/json`
- **Rate Limit**: 20 requests per minute per client IP
- **Request Body**:
```json
{
  "session_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "message": "What are your pricing plans?",
  "visitor_id": "usr_anon_9281"
}
```
- **Response Format**: `text/event-stream`
- **Stream Event Schemas**:
  - Token chunk:
    ```
    data: {"type": "token", "content": "Our"}
    data: {"type": "token", "content": " Starter"}
    data: {"type": "token", "content": " plan"}
    ```
  - Final metadata:
    ```
    data: {
      "type": "meta",
      "session_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
      "sources": [
        {"title": "Pricing & Plans", "url": "https://example.com/pricing"}
      ],
      "latency_ms": 680,
      "tokens": 218
    }
    ```

### 5.3 Retrieve Session History
- `GET /api/v1/sessions/{session_id}`
- **Response**: `200 OK`
```json
{
  "session_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "messages": [
    {
      "id": 101,
      "role": "user",
      "content": "What are your pricing plans?",
      "sources": [],
      "tokens_used": 0,
      "latency_ms": 0,
      "created_at": "2026-11-06T12:00:00Z"
    },
    {
      "id": 102,
      "role": "assistant",
      "content": "We offer Starter ($29/mo) and Pro ($99/mo)...",
      "sources": [{"title": "Pricing & Plans", "url": "https://example.com/pricing"}],
      "tokens_used": 218,
      "latency_ms": 680,
      "created_at": "2026-11-06T12:00:01Z"
    }
  ]
}
```

### 5.4 Ingest Content & Web Crawl
- `POST /api/v1/ingest`
- **Headers**:
  - `X-API-Key: demo-secret-key-2026`
  - `Content-Type: application/json`
- **Request Body**:
```json
{
  "urls": ["https://fastapi.tiangolo.com/tutorial/first-steps/"],
  "faqs": [
    {
      "question": "What is the refund policy?",
      "answer": "We offer a 14-day no-questions-asked money-back guarantee.",
      "url": "https://acmecloud.ai/refund-policy",
      "title": "Refund Policy"
    }
  ]
}
```
- **Response**: `200 OK`
```json
{
  "status": "success",
  "chunks_indexed": 14,
  "urls_processed": 1,
  "faqs_processed": 1
}
```

---

## 6. Security, Rate Limiting & Guardrails
1. **Prompt Injection Defense & Hallucination Guard**:
   - The system prompt strictly prohibits speculation, requires citing known URLs, and triggers human support handoff when knowledge is missing.
2. **Rate Limiting**:
   - `slowapi` enforces per-IP limits with custom `429 Too Many Requests` JSON error handlers.
3. **Ingestion Authentication**:
   - `X-API-Key` header enforced with constant-time comparison.
4. **Resilient Local Fallback**:
   - Built-in fallback database and mock LLM handlers ensure that tests and offline previews pass cleanly even before live Supabase or OpenAI credentials are configured.

