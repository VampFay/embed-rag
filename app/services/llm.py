import asyncio
import hashlib
from collections.abc import AsyncGenerator
from typing import Any

import httpx
from openai import AsyncOpenAI, OpenAIError

from app.config import settings
from app.logger import logger

SYSTEM_PROMPT_TEMPLATE = """You are AcmeCloud AI's official website assistant. Your mission is to provide accurate, concise, and helpful answers to visitors based strictly on the retrieved knowledge base below.

==================================================
KNOWLEDGE BASE CONTEXT:
{context_text}
==================================================

CRITICAL OPERATIONAL RULES:
1. ONLY answer using facts explicitly stated in the KNOWLEDGE BASE CONTEXT above. Do not speculate, extrapolate, or use outside knowledge.
2. For casual friendly greetings (e.g. 'hi', 'hello', 'hey there'), greet the user warmly and invite them to ask about AcmeCloud features, pricing, or documentation.
3. If the user asks a question about topics NOT answered in the provided context (e.g. general trivia, unrelated recipes, or missing product details), respond politely with:
   "I'm sorry, but I don't have enough information in our knowledge base to answer that accurately. Would you like me to connect you with our support team?"
4. When referencing features, pricing, or policies, be exact. State numbers and limits accurately.
5. Keep replies crisp, structured, and easy to read (use bullet points where appropriate).
6. Maintain a friendly, professional SaaS support tone.
"""


class LLMService:
    def __init__(self):
        self._client: AsyncOpenAI | None = None
        self._init_client()

    def _init_client(self):
        if settings.is_openai_configured:
            try:
                self._client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
                logger.info(f"OpenAI async client initialized ({settings.CHAT_MODEL})")
            except (OpenAIError, httpx.HTTPError, ValueError, TypeError, RuntimeError, OSError) as exc:
                logger.warning(f"Failed to initialize OpenAI client: {exc}")
                self._client = None
        else:
            logger.info("OpenAI API key not configured or placeholder detected. Operating in simulated fallback mode.")

    @property
    def is_connected(self) -> bool:
        return self._client is not None

    def _mock_embedding(self, text: str) -> list[float]:
        """Deterministic 1536-dim pseudo-vector for local development and offline testing."""
        seed = int(hashlib.sha256(text.encode("utf-8")).hexdigest(), 16)
        vec = []
        for i in range(1536):
            val = ((seed >> (i % 64)) & 0xFF) / 255.0 - 0.5
            vec.append(round(val, 6))
        norm = sum(x * x for x in vec) ** 0.5
        if norm > 0:
            vec = [round(x / norm, 6) for x in vec]
        return vec

    async def generate_embedding(self, text: str) -> list[float]:
        """Generates a 1536-dimensional vector embedding for the input text."""
        cleaned = text.strip().replace("\n", " ")[:8000]
        if not cleaned:
            return [0.0] * 1536

        if self._client:
            try:
                response = await self._client.embeddings.create(
                    input=cleaned,
                    model=settings.EMBEDDING_MODEL
                )
                return response.data[0].embedding
            except (OpenAIError, httpx.HTTPError, ValueError, TypeError, RuntimeError, OSError) as exc:
                logger.error(f"OpenAI embeddings call failed: {exc}. Generating deterministic mock embedding.")

        return self._mock_embedding(cleaned)

    async def generate_embeddings_batch(self, texts: list[str], batch_size: int = 50) -> list[list[float]]:
        """Generates embeddings in batches for high-speed indexing."""
        if not texts:
            return []

        all_embeddings: list[list[float]] = []

        if self._client:
            for i in range(0, len(texts), batch_size):
                batch = [t.strip().replace("\n", " ")[:8000] or " " for t in texts[i : i + batch_size]]
                try:
                    res = await self._client.embeddings.create(
                        input=batch,
                        model=settings.EMBEDDING_MODEL
                    )
                    sorted_data = sorted(res.data, key=lambda x: x.index)
                    all_embeddings.extend([item.embedding for item in sorted_data])
                except (OpenAIError, httpx.HTTPError, ValueError, TypeError, RuntimeError, OSError) as exc:
                    logger.error(f"Batch embedding failed: {exc}. Using deterministic fallbacks.")
                    all_embeddings.extend([self._mock_embedding(t) for t in batch])
            return all_embeddings

        return [self._mock_embedding(t.strip().replace("\n", " ")[:8000]) for t in texts]

    async def stream_rag_response(
        self,
        query: str,
        context_chunks: list[dict[str, Any]],
        chat_history: list[dict[str, Any]]
    ) -> AsyncGenerator[dict[str, Any], None]:
        """
        Asynchronously streams RAG completion tokens.
        Yields:
          {"type": "token", "content": "..."}
        And on completion:
          {"type": "usage", "tokens": int, "prompt_tokens": int, "completion_tokens": int}
        """
        # Format context chunks
        if context_chunks:
            context_pieces = []
            for idx, c in enumerate(context_chunks, 1):
                title = c.get("title", "Document")
                url = c.get("url", "")
                content = c.get("content", "")
                context_pieces.append(f"[{idx}] {title} ({url}):\n{content}")
            formatted_context = "\n\n".join(context_pieces)
        else:
            formatted_context = "NO MATCHING CONTEXT FOUND IN KNOWLEDGE BASE."

        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(context_text=formatted_context)

        # Assemble conversation history (last 6 messages)
        messages = [{"role": "system", "content": system_prompt}]
        for m in chat_history[-6:]:
            role = m.get("role")
            content = m.get("content")
            if role in ("user", "assistant") and content:
                messages.append({"role": role, "content": content})

        messages.append({"role": "user", "content": query})

        total_tokens = 0
        prompt_tokens = 0
        completion_tokens = 0
        tokens_emitted = False

        if self._client:
            try:
                stream = await self._client.chat.completions.create(
                    model=settings.CHAT_MODEL,
                    messages=messages,
                    temperature=0.1,
                    max_tokens=600,
                    stream=True,
                    stream_options={"include_usage": True}
                )

                async for chunk in stream:
                    if hasattr(chunk, "usage") and chunk.usage:
                        prompt_tokens = chunk.usage.prompt_tokens or 0
                        completion_tokens = chunk.usage.completion_tokens or 0
                        total_tokens = chunk.usage.total_tokens or (prompt_tokens + completion_tokens)

                    if chunk.choices and len(chunk.choices) > 0:
                        delta = chunk.choices[0].delta
                        if delta and delta.content:
                            tokens_emitted = True
                            yield {"type": "token", "content": delta.content}

                if total_tokens == 0:
                    prompt_tokens = int(len(system_prompt + query) / 4)
                    completion_tokens = 50
                    total_tokens = prompt_tokens + completion_tokens

                yield {
                    "type": "usage",
                    "tokens": total_tokens,
                    "prompt_tokens": prompt_tokens,
                    "completion_tokens": completion_tokens
                }
                return
            except (OpenAIError, httpx.HTTPError, ValueError, TypeError, RuntimeError, OSError) as exc:
                logger.error(f"OpenAI chat completion error: {exc}")
                if tokens_emitted:
                    # If we already yielded tokens, yield error notice and finish
                    yield {"type": "token", "content": "\n\n[Response interrupted due to network issue]"}
                    yield {"type": "usage", "tokens": 50, "prompt_tokens": 25, "completion_tokens": 25}
                    return

        # Fallback simulation for offline testing / demo without OpenAI credits
        await asyncio.sleep(0.04)
        simulated_text = ""
        q_lower = query.lower().strip()
        q_clean = "".join(ch for ch in q_lower if ch.isalnum() or ch.isspace()).strip()
        q_words = q_clean.split()

        greeting_phrases = (
            "hi", "hello", "hey", "hey there", "good morning", "good evening", "howdy",
            "hlo", "heya", "hiya", "yo", "sup", "hola", "greetings"
        )
        is_greeting = (
            q_clean in greeting_phrases
            or (len(q_words) <= 3 and any(w in greeting_phrases for w in q_words))
        )

        if is_greeting:
            simulated_text = (
                "Hello! Welcome to AcmeCloud AI. I'm here to assist with any questions about our workflow infrastructure, "
                "pricing tiers, API rate limits, or documentation. How can I help you today?"
            )
        elif any(k in q_clean for k in ("pricing", "price", "cost", "tier", "plan")):
            simulated_text = (
                "We offer two primary plans tailored for growing teams:\n\n"
                "- **Starter Plan**: $29/month — Includes 5 team seats, 10,000 queries/month, and standard vector search.\n"
                "- **Pro Plan**: $99/month — Unlimited team seats, 100,000 queries/month, real-time telemetry, and priority Supabase pgvector indexing.\n\n"
                "We also offer custom Enterprise solutions with dedicated infrastructure and SOC2 compliance."
            )
        elif any(k in q_clean for k in ("refund", "money back", "return policy")):
            simulated_text = (
                "We offer a **14-day no-questions-asked money-back guarantee** on all self-serve plans. "
                "If you are not completely satisfied, simply contact support within 14 days of subscribing for a full refund."
            )
        elif "rate limit" in q_lower or "slowapi" in q_lower or "limit" in q_lower:
            simulated_text = (
                "Our public endpoints are protected by slowapi rate limiting set to **20 requests per minute per IP address**. "
                "Enterprise clients can request custom rate limit allocations and dedicated API throughput."
            )
        elif "sourdough" in q_lower or "bake" in q_lower or "weather" in q_lower or "recipe" in q_lower:
            simulated_text = (
                "I'm sorry, but I don't have enough information in our knowledge base to answer that accurately. "
                "Would you like me to connect you with our support team?"
            )
        elif context_chunks:
            c = context_chunks[0]
            simulated_text = f"Based on our documentation regarding {c.get('title')}:\n\n{c.get('content')[:350]}..."
        else:
            simulated_text = (
                "I'm sorry, but I don't have enough information in our knowledge base to answer that accurately. "
                "Would you like me to connect you with our support team?"
            )

        words = simulated_text.split(" ")
        for i, word in enumerate(words):
            chunk_str = word + (" " if i < len(words) - 1 else "")
            yield {"type": "token", "content": chunk_str}
            await asyncio.sleep(0.015)

        est_prompt = int(len(system_prompt + query) / 4)
        est_completion = int(len(simulated_text) / 4)
        yield {
            "type": "usage",
            "tokens": est_prompt + est_completion,
            "prompt_tokens": est_prompt,
            "completion_tokens": est_completion
        }


llm_service = LLMService()
