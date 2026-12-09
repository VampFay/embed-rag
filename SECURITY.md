# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities privately via [GitHub Security Advisories](https://github.com/VampFay/embed-rag/security/advisories/new).

Do **not** open public GitHub issues with exploit details, credentials, or proof-of-concept payloads. When submitting a report, please include:

- The affected component or endpoint (for example, `POST /api/v1/ingest`, `POST /api/v1/chat`, or `frontend/widget.js`)
- Steps to reproduce the issue and any relevant configuration context
- Potential impact and suggested remediation, if known

## Implemented Security Controls & Operational Boundaries

### 1. Admin Ingestion Authentication & SSRF Bounds (`app/routers/ingest.py`, `app/models.py`, `app/services/scraper.py`)

- **API Key Authorization:** `POST /api/v1/ingest` requires the `X-API-Key` header via `verify_admin_key`, verified against `settings.ADMIN_API_KEY` using constant-time comparison (`secrets.compare_digest`).
- **URL Scheme Validation:** `IngestRequest.urls` validates each target URL using Pydantic `HttpUrl`, restricting accepted schemes to `http://` and `https://`.
- **Concurrency & Timeout Caps:** URL scraping executes under `asyncio.Semaphore(5)` bounded concurrency with a per-request HTTP timeout of `12.0s` (`fetch_and_clean_url`).
- **Operational Boundary (SSRF):** `fetch_and_clean_url` uses `httpx.AsyncClient(timeout=timeout_seconds, follow_redirects=True)` and does **not** perform DNS resolution checks or block private, loopback, link-local, or cloud-metadata IP/CIDR ranges in Python application code. Operators must keep `ADMIN_API_KEY` confidential (never expose it in frontend or client code) and enforce network-level egress filtering in production deployments when ingesting untrusted URLs.

### 2. Markdown & URL Sanitization (`frontend/widget.js`)

- **Markdown Escaping:** `formatMarkdown(text)` escapes `&`, `<`, and `>` (`&amp;`, `&lt;`, `&gt;`) before applying regex formatting for code blocks, inline code, emphasis, lists, and links (`[title](https?://...)` rendered with `target='_blank' rel='noopener noreferrer'`).
- **Citation URL Sanitization:** `sanitizeUrl(url)` restricts source citation links to `http://` and `https://` URLs and returns `"#"` for any other scheme (blocking `javascript:` and `data:` URIs). Rendered citation anchors use `target="_blank"` and `rel="noopener noreferrer"`.
- **Trust Boundary:** `formatMarkdown` outputs single-quoted `href='$2'` attributes and citation pill rendering inserts `src.title` into `innerHTML`, so ingested document metadata (`title` and `url`) is treated as trusted admin-ingested data.

### 3. Chat Validation, Rate Limiting, CORS & Secrets (`app/models.py`, `app/routers/chat.py`, `app/main.py`, `app/config.py`)

- **Input Bounds:** `ChatRequest.message` is constrained to `1..1500` characters, `visitor_id` to `128` characters, and `session_id` to a valid `UUID`.
- **Rate Limiting:** `POST /api/v1/chat` is rate-limited via `SlowAPI` (`@limiter.limit("20/minute")` per IP address).
- **CORS:** `CORSMiddleware` automatically disables `allow_credentials` when `ALLOWED_ORIGINS` is configured as wildcard `*`.
- **Server-Side Secrets:** `OPENAI_API_KEY`, `SUPABASE_SERVICE_ROLE_KEY`, and `ADMIN_API_KEY` are loaded via `pydantic-settings` on the backend and must never be bundled into client-facing assets.
