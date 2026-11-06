# EmbedRAG — Technical Interview & Client Discussion Cheat Sheet

Use these concise, high-conviction answers when the client asks technical questions on your introductory call or in Upwork messages:

---

### 1. "Why Supabase pgvector instead of Pinecone, Weaviate, or Qdrant?"
> **Your Answer:**
> *"For a website chatbot or early MVP, having your relational data (users, sessions, chat messages, billing) in one database and your vector embeddings in a separate third-party service creates synchronization headaches, double network latency, and two distinct monthly bills. Supabase with `pgvector` allows us to query documents, join with session permissions, and run cosine similarity searches in a single ACID transaction via PostgreSQL stored procedures (`match_documents`). Plus, using pgvector’s HNSW index gives sub-10ms lookup times over hundreds of thousands of vectors with zero data sync lag."*

---

### 2. "Why Server-Sent Events (SSE) instead of WebSockets or regular polling?"
> **Your Answer:**
> *"WebSockets require stateful connection persistence across server instances, complicated load balancing stickiness, and heartbeat maintenance. Regular HTTP polling adds latency and wastes tokens. SSE (Server-Sent Events) runs over standard unidirectional HTTP with native browser `ReadableStream` support, works through corporate proxies and firewalls without custom protocols, and lets tokens stream immediately with sub-second time-to-first-token (TTFT)."*

---

### 3. "How do you ensure the chatbot doesn't hallucinate or make things up?"
> **Your Answer:**
> *"We implement a 3-layer guardrail system:
> 1. **Similarity Threshold Filtering:** If cosine similarity drops below 0.35, the chunk is discarded.
> 2. **Strict System Prompt Constraints:** The LLM is explicitly instructed that it is only authorized to use the provided context chunks and is penalized for outside speculation.
> 3. **Deterministic Fallback Routing:** When relevant context is absent, the bot politely states it doesn't have sufficient documentation and offers immediate human support routing instead of guessing."*

---

### 4. "How do you track and optimize OpenAI API costs?"
> **Your Answer:**
> *"We use `stream_options={'include_usage': True}` on `gpt-4o-mini`, capturing the exact prompt tokens and completion tokens on the final stream event. We record `tokens_used` and `latency_ms` in the `chat_messages` table on every turn. We also cap conversation history to the last 6 turns and limit retrieved chunks to 4 to ensure prompt payloads stay under 2,000 tokens per request."*

---

### 5. "How do you handle API abuse and rate limiting?"
> **Your Answer:**
> *"We use `SlowAPI` (built on Redis/in-memory limits) with IP-based throttling set to 20 requests per minute on public endpoints. Administrative ingestion endpoints (`POST /api/v1/ingest`) are protected by an `X-API-Key` header with constant-time cryptographic verification (`secrets.compare_digest`) to prevent timing attacks."*

---

### 6. "How long will it take to deploy this for our actual website and documents?"
> **Your Answer:**
> *"Because I've already built this modular MVP, connecting your actual domain, sitemap, and FAQs takes 2 to 3 days. We can crawl your existing documentation using our ingestion pipeline, tweak the brand styling in `widget.css`, and deploy to Render, Railway, or AWS ECS in less than a week."*

