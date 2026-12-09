import math
import threading
import uuid
from datetime import datetime, timezone
from typing import Any
from uuid import UUID

import httpx
from postgrest import APIError as PostgrestAPIError

from app.config import settings
from app.logger import logger
from supabase import Client, SupabaseException, create_client


def get_iso_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class InMemoryDatabaseFallback:
    """
    In-memory vector & session fallback store used for local testing,
    pytest runs, or when live Supabase credentials have not yet been populated.
    Thread-safe implementation with re-entrant lock.
    """
    def __init__(self):
        self._lock = threading.RLock()
        self.sessions: dict[str, dict[str, Any]] = {}
        self.messages: list[dict[str, Any]] = []
        self.documents: list[dict[str, Any]] = []
        self.next_message_id = 1
        self.next_doc_id = 1

    def get_or_create_session(self, session_id: UUID | None = None, visitor_id: str | None = None) -> dict[str, Any]:
        with self._lock:
            sid_str = str(session_id) if session_id else str(uuid.uuid4())
            if sid_str in self.sessions:
                return self.sessions[sid_str]
            
            session_record = {
                "id": sid_str,
                "visitor_id": visitor_id,
                "metadata": {},
                "created_at": get_iso_now()
            }
            self.sessions[sid_str] = session_record
            return session_record

    def get_recent_messages(self, session_id: UUID, limit: int = 6) -> list[dict[str, Any]]:
        with self._lock:
            sid_str = str(session_id)
            matching = [m for m in self.messages if m["session_id"] == sid_str]
            matching.sort(key=lambda x: str(x["created_at"]))
            return matching[-limit:]

    def get_all_session_messages(self, session_id: UUID) -> list[dict[str, Any]]:
        with self._lock:
            sid_str = str(session_id)
            matching = [m for m in self.messages if m["session_id"] == sid_str]
            matching.sort(key=lambda x: str(x["created_at"]))
            return matching

    def save_message(
        self,
        session_id: UUID,
        role: str,
        content: str,
        sources: list[dict[str, Any]] | None = None,
        tokens_used: int = 0,
        latency_ms: int = 0
    ) -> dict[str, Any]:
        with self._lock:
            msg = {
                "id": self.next_message_id,
                "session_id": str(session_id),
                "role": role,
                "content": content,
                "sources": sources or [],
                "tokens_used": tokens_used,
                "latency_ms": latency_ms,
                "created_at": get_iso_now()
            }
            self.next_message_id += 1
            self.messages.append(msg)
            return msg

    def insert_document_chunks(self, chunks: list[dict[str, Any]]) -> int:
        with self._lock:
            for c in chunks:
                doc = {
                    "id": self.next_doc_id,
                    "url": c.get("url", ""),
                    "title": c.get("title", ""),
                    "content": c.get("content", ""),
                    "metadata": c.get("metadata", {}),
                    "embedding": c.get("embedding", []),
                    "created_at": get_iso_now()
                }
                self.next_doc_id += 1
                self.documents.append(doc)
            return len(chunks)

    def search_similar_chunks(
        self,
        query_embedding: list[float],
        threshold: float = 0.35,
        count: int = 4,
        query_text: str | None = None
    ) -> list[dict[str, Any]]:
        with self._lock:
            if not self.documents:
                return []
            docs_snapshot = list(self.documents)

        # Extract meaningful keywords for offline fallback matching
        query_words = set()
        if query_text:
            clean_q = "".join(ch for ch in query_text.lower() if ch.isalnum() or ch.isspace())
            stop_words = {"what", "are", "your", "is", "the", "how", "do", "you", "to", "for", "a", "an", "and", "in", "of", "on", "can", "i"}
            query_words = {w for w in clean_q.split() if len(w) > 2 and w not in stop_words}

        scored = []
        for doc in docs_snapshot:
            doc_emb = doc.get("embedding", [])
            sim = 0.0
            if doc_emb and query_embedding and len(doc_emb) == len(query_embedding):
                # Cosine similarity: (A · B) / (||A|| * ||B||)
                dot = sum(a * b for a, b in zip(doc_emb, query_embedding))
                norm_a = math.sqrt(sum(a * a for a in doc_emb))
                norm_b = math.sqrt(sum(b * b for b in query_embedding))
                if norm_a > 0 and norm_b > 0:
                    sim = dot / (norm_a * norm_b)

            # In offline/mock mode, enhance scoring using keyword matching against title and content
            if not settings.is_openai_configured and query_words:
                doc_text = (doc.get("title", "") + " " + doc.get("content", "")).lower()
                doc_words = set("".join(ch for ch in doc_text if ch.isalnum() or ch.isspace()).split())
                overlap = query_words.intersection(doc_words)
                if overlap:
                    sim = max(sim, 0.85 + min(len(overlap) * 0.03, 0.12))
                else:
                    sim = min(sim, 0.20)

            if sim >= threshold:
                scored.append({
                    "id": doc["id"],
                    "url": doc["url"],
                    "title": doc["title"],
                    "content": doc["content"],
                    "similarity": round(sim, 4)
                })

        scored.sort(key=lambda x: x["similarity"], reverse=True)
        return scored[:count]


# Global in-memory instance
fallback_db = InMemoryDatabaseFallback()


class DatabaseService:
    def __init__(self):
        self._supabase: Client | None = None
        self._init_client()

    def _init_client(self):
        if settings.is_supabase_configured:
            try:
                self._supabase = create_client(
                    supabase_url=settings.SUPABASE_URL,
                    supabase_key=settings.SUPABASE_SERVICE_ROLE_KEY
                )
                logger.info(f"Supabase client initialized successfully ({settings.SUPABASE_URL})")
            except (SupabaseException, PostgrestAPIError, httpx.HTTPError, OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
                logger.warning(f"Failed to initialize Supabase client, using fallback: {exc}")
                self._supabase = None
        else:
            logger.info("Supabase credentials not configured or using placeholders. Operating in local fallback mode.")

    @property
    def is_connected(self) -> bool:
        return self._supabase is not None

    async def get_or_create_session(
        self,
        session_id: UUID | None = None,
        visitor_id: str | None = None
    ) -> dict[str, Any]:
        if not self._supabase:
            return fallback_db.get_or_create_session(session_id, visitor_id)

        try:
            if session_id:
                res = self._supabase.table("chat_sessions").select("*").eq("id", str(session_id)).execute()
                if res.data and len(res.data) > 0:
                    return res.data[0]

            new_id = str(session_id) if session_id else str(uuid.uuid4())
            new_session = {
                "id": new_id,
                "visitor_id": visitor_id,
                "metadata": {}
            }
            res = self._supabase.table("chat_sessions").insert(new_session).execute()
            return res.data[0] if res.data else new_session
        except (SupabaseException, PostgrestAPIError, httpx.HTTPError, OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            logger.error(f"Supabase get_or_create_session failed: {exc}. Falling back to in-memory store.")
            return fallback_db.get_or_create_session(session_id, visitor_id)

    async def get_recent_messages(self, session_id: UUID, limit: int = 6) -> list[dict[str, Any]]:
        if not self._supabase:
            return fallback_db.get_recent_messages(session_id, limit)

        try:
            res = (
                self._supabase.table("chat_messages")
                .select("id, session_id, role, content, sources, tokens_used, latency_ms, created_at")
                .eq("session_id", str(session_id))
                .order("created_at", desc=True)
                .limit(limit)
                .execute()
            )
            return list(reversed(res.data or []))
        except (SupabaseException, PostgrestAPIError, httpx.HTTPError, OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            logger.error(f"Supabase get_recent_messages failed: {exc}. Falling back to in-memory store.")
            return fallback_db.get_recent_messages(session_id, limit)

    async def get_all_session_messages(self, session_id: UUID) -> list[dict[str, Any]]:
        if not self._supabase:
            return fallback_db.get_all_session_messages(session_id)

        try:
            res = (
                self._supabase.table("chat_messages")
                .select("id, session_id, role, content, sources, tokens_used, latency_ms, created_at")
                .eq("session_id", str(session_id))
                .order("created_at", desc=False)
                .execute()
            )
            return res.data or []
        except (SupabaseException, PostgrestAPIError, httpx.HTTPError, OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            logger.error(f"Supabase get_all_session_messages failed: {exc}")
            return fallback_db.get_all_session_messages(session_id)

    async def save_message(
        self,
        session_id: UUID,
        role: str,
        content: str,
        sources: list[dict[str, Any]] | None = None,
        tokens_used: int = 0,
        latency_ms: int = 0
    ) -> dict[str, Any]:
        if not self._supabase:
            return fallback_db.save_message(session_id, role, content, sources, tokens_used, latency_ms)

        try:
            record = {
                "session_id": str(session_id),
                "role": role,
                "content": content,
                "sources": sources or [],
                "tokens_used": tokens_used,
                "latency_ms": latency_ms
            }
            res = self._supabase.table("chat_messages").insert(record).execute()
            return res.data[0] if res.data else record
        except (SupabaseException, PostgrestAPIError, httpx.HTTPError, OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            logger.error(f"Supabase save_message failed: {exc}. Saving to fallback store.")
            return fallback_db.save_message(session_id, role, content, sources, tokens_used, latency_ms)

    async def insert_document_chunks(self, chunks: list[dict[str, Any]]) -> int:
        if not chunks:
            return 0

        if not self._supabase:
            return fallback_db.insert_document_chunks(chunks)

        try:
            batch_size = 50
            total_inserted = 0
            for i in range(0, len(chunks), batch_size):
                batch = chunks[i : i + batch_size]
                res = self._supabase.table("documents").insert(batch).execute()
                total_inserted += len(res.data or batch)
            return total_inserted
        except (SupabaseException, PostgrestAPIError, httpx.HTTPError, OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            logger.error(f"Supabase insert_document_chunks failed: {exc}. Saving to fallback store.")
            return fallback_db.insert_document_chunks(chunks)

    async def search_similar_chunks(
        self,
        query_embedding: list[float],
        threshold: float = 0.35,
        count: int = 4,
        query_text: str | None = None
    ) -> list[dict[str, Any]]:
        if not self._supabase:
            return fallback_db.search_similar_chunks(query_embedding, threshold, count, query_text=query_text)

        try:
            params = {
                "query_embedding": query_embedding,
                "match_threshold": threshold,
                "match_count": count
            }
            res = self._supabase.rpc("match_documents", params).execute()
            return res.data or []
        except (SupabaseException, PostgrestAPIError, httpx.HTTPError, OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
            logger.error(f"Supabase match_documents RPC failed: {exc}. Using fallback search.")
            return fallback_db.search_similar_chunks(query_embedding, threshold, count, query_text=query_text)


db_service = DatabaseService()
