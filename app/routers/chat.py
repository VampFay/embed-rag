import asyncio
import json
import time
from collections.abc import AsyncGenerator
from typing import Any
from uuid import UUID

import httpx
from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from openai import OpenAIError
from slowapi import Limiter
from slowapi.util import get_remote_address

from app.logger import logger
from app.models import (
    ChatRequest,
    MessageResponse,
    SessionHistoryResponse,
    SourceCitation,
    get_utc_now,
)
from app.services.database import db_service
from app.services.llm import llm_service

router = APIRouter(prefix="/api/v1", tags=["Chat & Streaming Sessions"])
limiter = Limiter(key_func=get_remote_address)


def deduplicate_sources(chunks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicates matched chunks by URL preserving the highest similarity score."""
    seen_urls = set()
    sources = []
    for c in chunks:
        url = c.get("url")
        if url and url not in seen_urls:
            seen_urls.add(url)
            sources.append({
                "title": c.get("title", "Reference"),
                "url": url,
                "similarity": c.get("similarity", 0.0)
            })
    return sources


async def chat_event_generator(
    chat_req: ChatRequest,
) -> AsyncGenerator[str, None]:
    start_time = time.perf_counter()
    full_response_text = []

    try:
        # 1. Ensure chat session exists in database
        session_data = await db_service.get_or_create_session(
            session_id=chat_req.session_id,
            visitor_id=chat_req.visitor_id
        )
        current_session_id = session_data["id"]

        # 2. Fetch prior conversation history (last 6 messages) BEFORE persisting current turn
        recent_history = await db_service.get_recent_messages(
            session_id=UUID(current_session_id),
            limit=6
        )

        # 3. Persist the current user message to chat_messages
        await db_service.save_message(
            session_id=UUID(current_session_id),
            role="user",
            content=chat_req.message,
            sources=[],
            tokens_used=0,
            latency_ms=0
        )

        # 4. Embed user question & retrieve semantic context chunks
        query_vector = await llm_service.generate_embedding(chat_req.message)
        matched_chunks = await db_service.search_similar_chunks(
            query_embedding=query_vector,
            threshold=0.35,
            count=4,
            query_text=chat_req.message
        )
        sources = deduplicate_sources(matched_chunks)

        # 5. Stream response tokens
        total_tokens = 0
        async for event in llm_service.stream_rag_response(
            query=chat_req.message,
            context_chunks=matched_chunks,
            chat_history=recent_history
        ):
            event_type = event.get("type")
            if event_type == "token":
                full_response_text.append(event["content"])
                payload = {"type": "token", "content": event["content"]}
                yield f"data: {json.dumps(payload)}\n\n"
            elif event_type == "error":
                err_payload = {
                    "type": "error",
                    "message": event.get("message", "A temporary streaming error occurred. Please try again.")
                }
                yield f"data: {json.dumps(err_payload)}\n\n"
                return
            elif event_type == "usage":
                total_tokens = event.get("tokens", 0)

        # 6. Stream completion telemetry & persist assistant message
        elapsed_ms = int((time.perf_counter() - start_time) * 1000)
        complete_text = "".join(full_response_text).strip()

        # If tokens were not reported by provider, estimate based on length
        if total_tokens <= 0:
            total_tokens = max(int(len(complete_text + chat_req.message) / 4), 30)

        await db_service.save_message(
            session_id=UUID(current_session_id),
            role="assistant",
            content=complete_text,
            sources=sources,
            tokens_used=total_tokens,
            latency_ms=elapsed_ms
        )

        # Send final metadata event containing source citations, tokens, and latency
        meta_payload = {
            "type": "meta",
            "session_id": current_session_id,
            "sources": sources,
            "latency_ms": elapsed_ms,
            "tokens": total_tokens
        }
        yield f"data: {json.dumps(meta_payload)}\n\n"

    except asyncio.CancelledError:
        logger.info("Client disconnected during SSE stream")
        raise
    except (OpenAIError, httpx.HTTPError, RuntimeError, ValueError, TypeError, KeyError, OSError) as exc:
        logger.exception(f"Unexpected streaming exception: {exc}")
        err_payload = {
            "type": "error",
            "message": "A temporary streaming error occurred. Please try again."
        }
        yield f"data: {json.dumps(err_payload)}\n\n"


@router.post(
    "/chat",
    summary="Stream conversational RAG response (Server-Sent Events)",
    description="Accepts user message, retrieves pgvector context, streams Markdown tokens, and logs latency and token usage."
)
@limiter.limit("20/minute")
async def chat_stream(
    request: Request,
    payload: ChatRequest
):
    generator = chat_event_generator(payload)

    return StreamingResponse(
        generator,
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no"
        }
    )


@router.get(
    "/sessions/{session_id}",
    response_model=SessionHistoryResponse,
    summary="Get conversation history for a session",
    description="Fetches all past messages, sources, and telemetry recorded for this session ID."
)
@limiter.limit("60/minute")
async def get_session_history(
    request: Request,
    session_id: UUID,
) -> SessionHistoryResponse:
    session = await db_service.get_session(session_id=session_id)
    if session is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Session not found"
        )
    raw_messages = await db_service.get_all_session_messages(session_id=session_id)

    formatted_messages = []
    for m in raw_messages:
        formatted_messages.append(
            MessageResponse(
                id=m["id"],
                role=m["role"],
                content=m["content"],
                sources=[SourceCitation(**s) for s in m.get("sources", [])],
                tokens_used=m.get("tokens_used", 0),
                latency_ms=m.get("latency_ms", 0),
                created_at=m["created_at"]
            )
        )

    return SessionHistoryResponse(
        session_id=UUID(session["id"]),
        visitor_id=session.get("visitor_id"),
        created_at=session.get("created_at") or get_utc_now(),
        messages=formatted_messages
    )
