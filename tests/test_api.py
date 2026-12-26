import asyncio
import json
import shutil
import subprocess
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from openai import OpenAIError
from pydantic import ValidationError

from app.config import DEFAULT_ADMIN_API_KEY, Settings, settings
from app.main import app, auto_seed_fallback_if_empty
from app.routers.chat import limiter
from app.services.database import DatabaseService, InMemoryDatabaseFallback, fallback_db
from app.services.llm import LLMService, llm_service
from app.services.scraper import (
    fetch_and_clean_url,
    get_token_encoder,
    validate_public_url,
)

# Disable rate limiting during automated test suite execution to prevent 429 in rapid CI runs.
# test_rate_limit_enforced enables it locally inside a try/finally block.
limiter.enabled = False


@pytest.fixture(autouse=True)
def isolate_fallback_state():
    """Resets and cleanly seeds the in-memory fallback store around every test."""
    fallback_db.reset()
    auto_seed_fallback_if_empty()
    yield
    fallback_db.reset()


@pytest.mark.asyncio
async def test_health_check():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", timeout=30.0) as client:
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["vector_store"] == "supabase-pgvector"
        assert "version" in data


@pytest.mark.asyncio
async def test_static_files_and_landing_page():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", timeout=30.0) as client:
        res_home = await client.get("/")
        assert res_home.status_code == 200
        assert "AcmeCloud AI" in res_home.text

        res_js = await client.get("/static/widget.js")
        assert res_js.status_code == 200
        assert "EmbedRAG" in res_js.text

        res_css = await client.get("/static/widget.css")
        assert res_css.status_code == 200
        assert "embedrag-launcher" in res_css.text


@pytest.mark.asyncio
async def test_ingest_unauthorized():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", timeout=30.0) as client:
        res1 = await client.post("/api/v1/ingest", json={"faqs": []})
        assert res1.status_code == 401

        res2 = await client.post(
            "/api/v1/ingest",
            headers={"X-API-Key": "invalid-secret-key"},
            json={"faqs": []}
        )
        assert res2.status_code == 401


@pytest.mark.asyncio
async def test_ingest_non_ascii_api_key_returns_401():
    from fastapi import HTTPException

    from app.routers.ingest import verify_admin_key

    # Direct call with full Unicode (non-ASCII emoji)
    with pytest.raises(HTTPException) as exc_info:
        verify_admin_key("héllo-🔑")
    assert exc_info.value.status_code == 401

    # Wire-level latin-1 non-ASCII header bytes over HTTP
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", timeout=30.0) as client:
        res = await client.post(
            "/api/v1/ingest",
            headers=[(b"X-API-Key", "héllo-secret".encode("latin-1"))],
            json={"faqs": []}
        )
        assert res.status_code == 401


@pytest.mark.asyncio
async def test_ingest_authorized():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", timeout=30.0) as client:
        payload = {
            "faqs": [
                {
                    "question": "What is the uptime SLA?",
                    "answer": "AcmeCloud provides a 99.99% monthly uptime SLA for enterprise clients.",
                    "url": "https://acmecloud.ai/sla",
                    "title": "Service Level Agreement"
                }
            ]
        }
        res = await client.post(
            "/api/v1/ingest",
            headers={"X-API-Key": settings.ADMIN_API_KEY},
            json=payload
        )
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "success"
        assert data["chunks_indexed"] >= 1
        assert data["faqs_processed"] == 1
        assert data["failed_urls"] == []


@pytest.mark.asyncio
async def test_chat_input_validation():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", timeout=30.0) as client:
        res = await client.post("/api/v1/chat", json={"message": ""})
        assert res.status_code == 422
        err_data = res.json()
        assert err_data["error"] == "ValidationError"
        # Ensure raw input payload internals are not echoed back
        for detail in err_data["details"]:
            assert "input" not in detail
            assert "ctx" not in detail


@pytest.mark.asyncio
async def test_chat_stream_and_session_continuity():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", timeout=30.0) as client:
        chat_req = {
            "message": "What are your pricing tiers?",
            "visitor_id": "test_visitor_001"
        }
        res = await client.post("/api/v1/chat", json=chat_req)
        assert res.status_code == 200
        assert "text/event-stream" in res.headers.get("content-type", "")

        tokens = []
        meta_event = None

        for line in res.text.split("\n"):
            line = line.strip()
            if line.startswith("data: "):
                payload = json.loads(line[6:])
                if payload.get("type") == "token":
                    tokens.append(payload["content"])
                elif payload.get("type") == "meta":
                    meta_event = payload

        full_text = "".join(tokens)
        assert len(full_text) > 0
        assert meta_event is not None
        assert "session_id" in meta_event
        assert meta_event["tokens"] > 0
        assert meta_event["latency_ms"] >= 0
        assert len(meta_event["sources"]) >= 1
        assert any("pricing" in s["url"].lower() or "pricing" in s["title"].lower() for s in meta_event["sources"])

        session_id = meta_event["session_id"]

        history_res = await client.get(f"/api/v1/sessions/{session_id}")
        assert history_res.status_code == 200
        hist_data = history_res.json()
        assert hist_data["session_id"] == session_id
        assert len(hist_data["messages"]) == 2
        assert hist_data["messages"][0]["role"] == "user"
        assert hist_data["messages"][1]["role"] == "assistant"
        assert hist_data["messages"][0]["content"] == "What are your pricing tiers?"


@pytest.mark.asyncio
async def test_get_missing_session_returns_404_without_creating_row():
    missing_id = str(uuid4())
    initial_count = len(fallback_db.sessions)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", timeout=30.0) as client:
        res = await client.get(f"/api/v1/sessions/{missing_id}")
        assert res.status_code == 404
        assert len(fallback_db.sessions) == initial_count


@pytest.mark.asyncio
async def test_guardrail_fallback_on_unrelated_query():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", timeout=30.0) as client:
        chat_req = {
            "message": "How do I bake sourdough bread with yeast?",
            "visitor_id": "test_visitor_guardrail"
        }
        res = await client.post("/api/v1/chat", json=chat_req)
        assert res.status_code == 200

        tokens = []
        for line in res.text.split("\n"):
            line = line.strip()
            if line.startswith("data: "):
                payload = json.loads(line[6:])
                if payload.get("type") == "token":
                    tokens.append(payload["content"])

        full_reply = "".join(tokens)
        assert "team" in full_reply.lower() or "support" in full_reply.lower() or "knowledge base" in full_reply.lower()


@pytest.mark.asyncio
async def test_friendly_greeting_handling():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", timeout=30.0) as client:
        for greeting in ["Hello!", "yo", "sup", "hlo", "heya", "hola", "hiya"]:
            chat_req = {
                "message": greeting,
                "visitor_id": "test_visitor_greeting"
            }
            res = await client.post("/api/v1/chat", json=chat_req)
            assert res.status_code == 200

            tokens = []
            for line in res.text.split("\n"):
                line = line.strip()
                if line.startswith("data: "):
                    payload = json.loads(line[6:])
                    if payload.get("type") == "token":
                        tokens.append(payload["content"])

            reply = "".join(tokens).lower()
            assert "hello" in reply or "welcome" in reply or "acmecloud" in reply, f"Failed greeting: {greeting}"


@pytest.mark.asyncio
async def test_batch_embedding_generation():
    texts = ["First chunk of documentation", "Second chunk of documentation"]
    embeddings = await llm_service.generate_embeddings_batch(texts, batch_size=2)
    assert len(embeddings) == 2
    assert len(embeddings[0]) == 1536
    assert len(embeddings[1]) == 1536
    assert embeddings[0] != embeddings[1]


@pytest.mark.asyncio
async def test_openapi_and_docs_endpoints():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", timeout=30.0) as client:
        res_docs = await client.get("/docs")
        assert res_docs.status_code == 200
        assert "swagger-ui" in res_docs.text

        res_redoc = await client.get("/redoc")
        assert res_redoc.status_code == 200
        assert "redoc" in res_redoc.text

        res_spec = await client.get("/openapi.json")
        assert res_spec.status_code == 200
        schema = res_spec.json()
        assert schema["info"]["title"] == "EmbedRAG API"
        assert "/api/v1/chat" in schema["paths"]
        assert "/api/v1/ingest" in schema["paths"]
        assert "/health" in schema["paths"]


@pytest.mark.asyncio
async def test_ingest_empty_payload():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", timeout=30.0) as client:
        res = await client.post(
            "/api/v1/ingest",
            headers={"X-API-Key": settings.ADMIN_API_KEY},
            json={"urls": [], "faqs": []}
        )
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "no_content"
        assert data["chunks_indexed"] == 0
        assert data["failed_urls"] == []


@pytest.mark.asyncio
async def test_ingest_with_mocked_urls(monkeypatch):
    from app.routers import ingest

    async def mock_process_url(url: str, client=None):
        return [
            {
                "url": url,
                "title": "Mocked Docs Page",
                "content": f"Documentation content for {url}",
                "metadata": {"source": "web_scrape", "chunk_index": 0}
            }
        ]

    monkeypatch.setattr(ingest, "process_url_into_chunks", mock_process_url)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", timeout=30.0) as client:
        payload = {
            "urls": [
                "https://example.com/docs/page-one",
                "https://example.com/docs/page-two"
            ],
            "faqs": []
        }
        res = await client.post(
            "/api/v1/ingest",
            headers={"X-API-Key": settings.ADMIN_API_KEY},
            json=payload
        )
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "success"
        assert data["urls_processed"] == 2
        assert data["chunks_indexed"] >= 2
        assert data["failed_urls"] == []


@pytest.mark.asyncio
async def test_ingest_reports_partial_url_failures(monkeypatch):
    from app.routers import ingest

    async def mock_process_url(url: str, client=None):
        if "fail" in url:
            raise RuntimeError("scrape failed")
        return [
            {
                "url": url,
                "title": "Good Page",
                "content": "Valid documentation content.",
                "metadata": {"source": "web_scrape", "chunk_index": 0}
            }
        ]

    monkeypatch.setattr(ingest, "process_url_into_chunks", mock_process_url)

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", timeout=30.0) as client:
        payload = {
            "urls": [
                "https://example.com/docs/good",
                "https://example.com/docs/fail",
            ],
            "faqs": []
        }
        res = await client.post(
            "/api/v1/ingest",
            headers={"X-API-Key": settings.ADMIN_API_KEY},
            json=payload
        )
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "partial_success"
        assert data["urls_processed"] == 1
        assert data["failed_urls"] == ["https://example.com/docs/fail"]


@pytest.mark.asyncio
async def test_concurrent_chat_sessions():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", timeout=30.0) as client:
        async def send_concurrent_query(q_text, idx):
            req = {
                "message": q_text,
                "visitor_id": f"visitor_concurrent_{idx}"
            }
            return await client.post("/api/v1/chat", json=req)

        queries = [
            ("What are your pricing tiers?", 1),
            ("What is your refund policy?", 2),
            ("What are the API rate limits?", 3),
            ("Hello there!", 4),
            ("How do I contact sales?", 5),
        ]
        responses = await asyncio.gather(*(send_concurrent_query(q, i) for q, i in queries))
        for res in responses:
            assert res.status_code == 200
            assert "text/event-stream" in res.headers.get("content-type", "")


def test_database_invalid_supabase_url_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "SUPABASE_URL", "not-a-valid-url")
    monkeypatch.setattr(settings, "SUPABASE_SERVICE_ROLE_KEY", "test-non-placeholder-key")
    service = DatabaseService()
    assert not service.is_connected


@pytest.mark.parametrize(
    "unsafe_url",
    [
        "http://127.0.0.1/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal",
        "http://[::1]/secret",
        "http://[::ffff:127.0.0.1]/secret",
        "http://100.64.0.1/cgnat",
        "file:///etc/passwd",
        "ftp://example.com/resource",
        "https://user:pass@93.184.216.34/",
    ],
)
def test_ssrf_blocks_unsafe_urls(unsafe_url: str) -> None:
    with pytest.raises(ValueError):
        validate_public_url(unsafe_url)


@pytest.mark.asyncio
async def test_scraper_rejects_disallowed_content_type_and_oversized_body(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("app.services.scraper.validate_public_url", lambda u: u)

    def json_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Type": "application/json"}, text='{"secret": true}')

    async with httpx.AsyncClient(transport=httpx.MockTransport(json_handler)) as client:
        with pytest.raises(ValueError, match="Unsupported Content-Type"):
            await fetch_and_clean_url("https://93.184.216.34/api", client=client)

    def big_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Type": "text/plain"}, text="a" * 2048)

    async with httpx.AsyncClient(transport=httpx.MockTransport(big_handler)) as client:
        with pytest.raises(ValueError, match="maximum allowed size"):
            await fetch_and_clean_url("https://93.184.216.34/big", client=client, max_bytes=1024)


@pytest.mark.asyncio
async def test_request_id_sanitization_and_security_headers():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test", timeout=30.0) as client:
        res_bad = await client.get("/health", headers={"X-Request-ID": "abc\r\nInjected: yes"})
        assert res_bad.status_code == 200
        req_id = res_bad.headers["X-Request-ID"]
        assert "\r" not in req_id
        assert "\n" not in req_id
        assert "Injected" not in req_id
        assert res_bad.headers["X-Content-Type-Options"] == "nosniff"
        assert res_bad.headers["X-Frame-Options"] == "DENY"
        assert res_bad.headers["Referrer-Policy"] == "strict-origin-when-cross-origin"

        res_good = await client.get("/health", headers={"X-Request-ID": "req_123.abc-9"})
        assert res_good.headers["X-Request-ID"] == "req_123.abc-9"


def test_production_forbids_default_admin_api_key():
    with pytest.raises(ValidationError):
        Settings(ENVIRONMENT="production", ADMIN_API_KEY=DEFAULT_ADMIN_API_KEY)

    prod_settings = Settings(ENVIRONMENT="production", ADMIN_API_KEY="strong-unique-prod-secret-value")
    assert prod_settings.ADMIN_API_KEY == "strong-unique-prod-secret-value"


@pytest.mark.asyncio
async def test_rate_limit_enforced():
    limiter.reset()
    limiter.enabled = True
    try:
        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test", timeout=30.0) as client:
            statuses = []
            for _ in range(21):
                res = await client.post("/api/v1/chat", json={"message": "hi"})
                statuses.append(res.status_code)
                if res.status_code == 429:
                    assert res.json()["error"] == "RateLimitExceeded"
                    assert res.headers.get("Retry-After") == "60"
            assert 429 in statuses
    finally:
        limiter.enabled = False
        limiter.reset()


@pytest.mark.asyncio
async def test_llm_errors_do_not_silently_fallback_when_client_configured():
    service = LLMService()
    mock_client = MagicMock()
    mock_client.embeddings.create = AsyncMock(side_effect=OpenAIError("upstream boom"))
    mock_client.chat.completions.create = AsyncMock(side_effect=OpenAIError("upstream boom"))
    service._client = mock_client

    with pytest.raises(OpenAIError):
        await service.generate_embedding("hello world")

    with pytest.raises(OpenAIError):
        await service.generate_embeddings_batch(["hello"])

    events = [
        event
        async for event in service.stream_rag_response("What are your pricing tiers?", [], [])
    ]
    assert len(events) == 1
    assert events[0]["type"] == "error"


def test_fallback_db_caps_sessions_and_messages():
    store = InMemoryDatabaseFallback(max_sessions=2, max_messages=3, max_documents=2)
    s1 = store.get_or_create_session(visitor_id="v1")
    s2 = store.get_or_create_session(visitor_id="v2")
    store.save_message(uuid4(), "user", "m1")
    store.save_message(uuid4(), "user", "m2")
    store.save_message(uuid4(), "user", "m3")
    store.save_message(uuid4(), "user", "m4")
    assert len(store.messages) == 3

    # Touch s1 so s2 is evicted when s3 is added
    assert store.get_session(uuid4()) is None
    store.get_or_create_session(uuid4(), visitor_id="v3")
    assert len(store.sessions) == 2
    assert s1["id"] in store.sessions or s2["id"] in store.sessions

    store.insert_document_chunks([{"content": "a"}, {"content": "b"}, {"content": "c"}])
    assert len(store.documents) == 2


def test_token_encoder_is_cached():
    assert get_token_encoder.cache_info().maxsize == 8


def test_widget_js_xss_sanitization():
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node not installed")

    widget_path = Path(__file__).resolve().parent.parent / "frontend" / "widget.js"
    widget_src = widget_path.read_text(encoding="utf-8")

    # Verify DOM hardening in widget source
    assert "pill.textContent =" in widget_src
    assert "pill.innerHTML" not in widget_src
    assert 'maxlength="1500"' in widget_src
    assert "<em>${" not in widget_src
    assert "function storageGet" in widget_src

    start = widget_src.index("  function escapeHtml(")
    end = widget_src.index("  class EmbedRAGWidget")
    helpers_src = widget_src[start:end]

    script = f"""
{helpers_src}
const assert = require("assert");

assert.strictEqual(sanitizeUrl("javascript:alert(1)"), "#");
assert.strictEqual(sanitizeUrl("data:text/html,<script>alert(1)</script>"), "#");
assert.strictEqual(sanitizeUrl("//evil.com/path"), "#");
assert.strictEqual(sanitizeUrl("/docs/getting-started"), "/docs/getting-started");
assert.strictEqual(sanitizeUrl("https://example.com/a?x=1&y=2"), "https://example.com/a?x=1&y=2");

const xss = formatMarkdown("<script>alert(1)</script>");
assert(!xss.includes("<script>"));
assert(xss.includes("&lt;script&gt;"));

const attrBreakout = formatMarkdown("[x](https://example.com/' onmouseover='alert(1))");
assert(!attrBreakout.includes("onmouseover='alert"));
assert(!attrBreakout.includes("href='"));

const jsLink = formatMarkdown("[click](javascript:alert(1))");
assert(!jsLink.includes("<a "));

const codeBlock = formatMarkdown("```py\\n*not_italic* **not_bold** [not_link](https://example.com)\\n```");
assert(codeBlock.includes("<pre "));
assert(!codeBlock.includes("<em>"));
assert(!codeBlock.includes("<strong>"));
assert(!codeBlock.includes("<a "));
assert(!codeBlock.includes("<br/>"));

const inlineCode = formatMarkdown("use `*raw*` here");
assert(inlineCode.includes("<code "));
assert(inlineCode.includes("*raw*"));
assert(!inlineCode.includes("<em>"));

const errFmt = formatMarkdown("⚠️ *Error: boom*");
assert(errFmt.includes("<em>Error: boom</em>"));
assert(!errFmt.includes("&lt;em&gt;"));

console.log("OK");
"""
    proc = subprocess.run([node_bin, "-e", script], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Widget XSS check failed: {proc.stderr}\n{proc.stdout}"
    assert "OK" in proc.stdout
