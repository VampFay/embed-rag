import hashlib
import json
import asyncio
from typing import List, Dict, Any, AsyncGenerator, Optional
from openai import AsyncOpenAI
from app.config import settings
from app.logger import logger


SYSTEM_PROMPT_TEMPLATE = """You are AcmeCloud AI's official website assistant. Your mission is to provide accurate, concise, and helpful answers to visitors based strictly on the retrieved knowledge base below.

==================================================
KNOWLEDGE BASE CONTEXT:
{context_text}
==================================================

CRITICAL OPERATIONAL RULES:
1. ONLY answer using facts explicitly stated in the KNOWLEDGE BASE CONTEXT above. Do not speculate, extrapolate, or use outside knowledge.
2. If the user asks a question that is NOT directly answered in the provided context (e.g. general knowledge, unrelated topics, or missing product details), respond politely with:
   "I'm sorry, but I don't have enough information in our knowledge base to answer that accurately. Would you like me to connect you with our support team?"
3. When referencing features, pricing, or policies, be exact. State numbers and limits accurately.
4. Keep replies crisp, structured, and easy to read (use bullet points where appropriate).
5. Maintain a friendly, professional SaaS support tone.
"""


class LLMService:
    def __init__(self):
        self._client: Optional[AsyncOpenAI] = None
        self._init_client()

    def _init_client(self):
        if settings.is_openai_configured:
            try:
                self._client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
                logger.info(f"OpenAI async client initialized ({settings.CHAT_MODEL})")
            except Exception as exc:
                logger.warning(f"Failed to initialize OpenAI client: {exc}")
                self._client = None
        else:
            logger.info("OpenAI API key not configured or placeholder detected. Operating in simulated fallback mode.")

    @property
    def is_connected(self) -> bool:
        return self._client is not None

    async def generate_embedding(self, text: str) -> List[float]:
        """Generates a 1536-dimensional vector embedding for the input text."""
        cleaned = text.strip().replace("\n", " ")
        if not cleaned:
            return [0.0] * 1536

        if self._client:
            try:
                response = await self._client.embeddings.create(
                    input=cleaned,
                    model=settings.EMBEDDING_MODEL
                )
                return response.data[0].embedding
            except Exception as exc:
                logger.error(f"OpenAI embeddings call failed: {exc}. Generating deterministic mock embedding.")

        # Deterministic 1536-dim pseudo-vector for local development/testing
        seed = int(hashlib.sha256(cleaned.encode("utf-8")).hexdigest(), 16)
        vec = []
        for i in range(1536):
            val = ((seed >> (i % 64)) & 0xFF) / 255.0 - 0.5
            vec.append(round(val, 6))
        # Normalize
        norm = sum(x * x for x in vec) ** 0.5
        if norm > 0:
            vec = [round(x / norm, 6) for x in vec]
        return vec

    async def stream_rag_response(
        self,
        query: str,
        context_chunks: List[Dict[str, Any]],
        chat_history: List[Dict[str, Any]]
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """
        Asynchronously streams the RAG chat completion tokens.
        Yields events:
          {"type": "token", "content": "..."}
        And on stream completion:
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

        # Append current user prompt
        messages.append({"role": "user", "content": query})

        total_tokens = 0
        prompt_tokens = 0
        completion_tokens = 0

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
                    # Check for token usage in the final stream chunk
                    if hasattr(chunk, "usage") and chunk.usage:
                        prompt_tokens = chunk.usage.prompt_tokens or 0
                        completion_tokens = chunk.usage.completion_tokens or 0
                        total_tokens = chunk.usage.total_tokens or (prompt_tokens + completion_tokens)

                    if chunk.choices and len(chunk.choices) > 0:
                        delta = chunk.choices[0].delta
                        if delta and delta.content:
                            yield {"type": "token", "content": delta.content}

                # If usage was not captured via stream_options, provide sensible estimate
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
            except Exception as exc:
                logger.error(f"OpenAI chat completion error: {exc}. Falling back to simulation.")

        # Fallback simulation for offline testing / demo without OpenAI credits
        await asyncio.sleep(0.05)
        simulated_text = ""
        
        # Check if query matches pricing, refund, or general demo queries
        q_lower = query.lower()
        if "pricing" in q_lower or "price" in q_lower or "cost" in q_lower or "tier" in q_lower:
            simulated_text = (
                "We offer two primary plans tailored for growing teams:\n\n"
                "- **Starter Plan**: $29/month — Includes 5 team members, 10,000 queries/month, and standard vector search.\n"
                "- **Pro Plan**: $99/month — Unlimited team members, 100,000 queries/month, real-time telemetry, and priority Supabase pgvector indexing.\n\n"
                "We also offer custom Enterprise solutions with dedicated infrastructure and SOC2 compliance."
            )
        elif "refund" in q_lower or "money back" in q_lower:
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
            # Answer using the first chunk content
            c = context_chunks[0]
            simulated_text = f"Based on our documentation regarding {c.get('title')}:\n\n{c.get('content')[:350]}..."
        else:
            simulated_text = (
                "I'm sorry, but I don't have enough information in our knowledge base to answer that accurately. "
                "Would you like me to connect you with our support team?"
            )

        # Stream words smoothly
        words = simulated_text.split(" ")
        for i, word in enumerate(words):
            chunk_str = word + (" " if i < len(words) - 1 else "")
            yield {"type": "token", "content": chunk_str}
            await asyncio.sleep(0.02)

        est_prompt = int(len(system_prompt + query) / 4)
        est_completion = int(len(simulated_text) / 4)
        yield {
            "type": "usage",
            "tokens": est_prompt + est_completion,
            "prompt_tokens": est_prompt,
            "completion_tokens": est_completion
        }


llm_service = LLMService()
