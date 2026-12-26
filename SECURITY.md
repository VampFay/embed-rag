# Security Policy

## Reporting a Vulnerability

Please report security vulnerabilities privately via [GitHub Security Advisories](https://github.com/VampFay/embed-rag/security/advisories/new).

Do **not** open public GitHub issues with exploit details, credentials, or proof-of-concept payloads. When submitting a report, please include:

- The affected component or endpoint (for example, `POST /api/v1/ingest`, `POST /api/v1/chat`, or `frontend/widget.js`)
- Steps to reproduce the issue and any relevant configuration context
- Potential impact and suggested remediation, if known

## Implemented Security Controls & Operational Boundaries

### 1. Admin Ingestion Authentication & SSRF Protection (`app/routers/ingest.py`, `app/services/scraper.py`, `app/config.py`)

- **API Key Authorization:** `POST /api/v1/ingest` requires `X-API-Key` verified via constant-time byte comparison (`secrets.compare_digest`). When `ENVIRONMENT=production`, startup validation rejects empty or default `ADMIN_API_KEY` values.
- **SSRF & Redirect Hardening:** `validate_public_url` restricts schemes to `http`/`https`, rejects embedded credentials, resolves hostnames, and blocks non-global, private, loopback, link-local, multicast, reserved, unspecified, CGNAT (`100.64.0.0/10`), and IPv4-mapped IPv6 targets on every redirect hop (`follow_redirects=False`, max `5` redirects).
- **Content-Type & Body Caps:** Scraping enforces a strict allowlist (`text/html`, `text/plain`, `application/xhtml+xml`), bounded concurrency (`asyncio.Semaphore(5)`), `12.0s` timeout, and a streamed `2 MB` maximum response size.
- **Operational Boundary (DNS Rebinding):** Because DNS resolution occurs prior to the HTTP socket connect, production deployments ingesting untrusted URLs should also enforce network-level egress filtering against internal/metadata CIDRs.

### 2. Widget XSS & URL Sanitization (`frontend/widget.js`)

- **Markdown Escaping:** `formatMarkdown` escapes `&`, `<`, `>`, `"`, and `'` before formatting, stashes fenced/inline code blocks and validated links with collision-free sentinels, and emits double-quoted, attribute-escaped `href` values with `target="_blank" rel="noopener noreferrer"`.
- **URL & Citation Hardening:** `sanitizeUrl` allows only `http://`, `https://`, and safe relative `/` paths (blocking `javascript:`, `data:`, and protocol-relative `//` URLs). Citation pills are constructed via DOM APIs (`textContent`) rather than `innerHTML`.

### 3. Chat Validation, Rate Limiting, Headers & Database RLS (`app/main.py`, `app/logger.py`, `app/routers/chat.py`, `supabase/schema.sql`)

- **Input Bounds & Rate Limiting:** `ChatRequest.message` is bounded to `1..1500` characters, `visitor_id` to `128` characters, and `session_id` to a valid `UUID`. `POST /api/v1/chat` is limited to `20/minute` and `GET /api/v1/sessions/{session_id}` to `60/minute` per IP via `SlowAPI`.
- **Security Headers & Request IDs:** `RequestIDMiddleware` sanitizes inbound `X-Request-ID` headers against CRLF injection and sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: strict-origin-when-cross-origin`.
- **Supabase RLS & CORS:** Row Level Security is enabled on `documents`, `chat_sessions`, and `chat_messages` (backend accesses via service role key). `CORSMiddleware` disables `allow_credentials` when `ALLOWED_ORIGINS=*`.
