import json
import pytest
from httpx import AsyncClient, ASGITransport
from app.main import app
from app.config import settings
from app.services.llm import llm_service


@pytest.mark.asyncio
async def test_health_check():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert data["vector_store"] == "supabase-pgvector"
        assert "version" in data


@pytest.mark.asyncio
async def test_static_files_and_landing_page():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. Landing page
        res_home = await client.get("/")
        assert res_home.status_code == 200
        assert "AcmeCloud AI" in res_home.text

        # 2. Static Widget JavaScript
        res_js = await client.get("/static/widget.js")
        assert res_js.status_code == 200
        assert "EmbedRAG" in res_js.text

        # 3. Static Widget CSS
        res_css = await client.get("/static/widget.css")
        assert res_css.status_code == 200
        assert "embedrag-launcher" in res_css.text


@pytest.mark.asyncio
async def test_ingest_unauthorized():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Missing header
        res1 = await client.post("/api/v1/ingest", json={"faqs": []})
        assert res1.status_code == 401

        # Invalid header
        res2 = await client.post(
            "/api/v1/ingest",
            headers={"X-API-Key": "invalid-secret-key"},
            json={"faqs": []}
        )
        assert res2.status_code == 401


@pytest.mark.asyncio
async def test_ingest_authorized():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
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


@pytest.mark.asyncio
async def test_chat_input_validation():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        # Empty string violates min_length=1
        res = await client.post("/api/v1/chat", json={"message": ""})
        assert res.status_code == 422
        err_data = res.json()
        assert err_data["error"] == "ValidationError"


@pytest.mark.asyncio
async def test_chat_stream_and_session_continuity():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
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
        # Confirm user message was not duplicated
        assert hist_data["messages"][0]["content"] == "What are your pricing tiers?"


@pytest.mark.asyncio
async def test_guardrail_fallback_on_unrelated_query():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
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
    async with AsyncClient(transport=transport, base_url="http://test") as client:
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
