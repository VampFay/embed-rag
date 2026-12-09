import asyncio
from typing import Any

import httpx

from app.logger import logger
from app.services.database import db_service
from app.services.llm import llm_service
from app.services.scraper import (
    chunk_text_by_tokens,
    process_faqs_into_chunks,
    process_url_into_chunks,
)

SAAS_FAQS: list[dict[str, Any]] = [
    {
        "question": "What are your pricing tiers and plans?",
        "answer": (
            "AcmeCloud AI provides two self-serve plans and one enterprise plan:\n"
            "1. Starter Plan ($29/month): Up to 5 team members, 10,000 chat messages/month, standard vector search, and community support.\n"
            "2. Pro Plan ($99/month): Unlimited team members, 100,000 chat messages/month, real-time token telemetry, priority Supabase pgvector indexing, and 24/7 email support.\n"
            "3. Enterprise Plan (Custom Pricing): Dedicated compute instances, custom SLA (99.99%), custom LLM model fine-tuning, and dedicated Slack support channel."
        ),
        "url": "https://acmecloud.ai/pricing",
        "title": "Pricing & Subscription Tiers"
    },
    {
        "question": "What is your refund policy?",
        "answer": (
            "We offer a 14-day no-questions-asked money-back guarantee for all self-serve plans (Starter and Pro). "
            "If you are not 100% satisfied with our service, simply email billing@acmecloud.ai or click 'Request Refund' inside your billing settings within 14 days of purchase."
        ),
        "url": "https://acmecloud.ai/refund-policy",
        "title": "Refund and Billing Policy"
    },
    {
        "question": "What are the API rate limits?",
        "answer": (
            "Our public website chat endpoints are rate-limited via SlowAPI to 20 requests per minute per IP address to safeguard against denial-of-service abuse. "
            "Authenticated API endpoints allow up to 1,000 requests per minute per API key. High-volume enterprise customers can request higher custom limits."
        ),
        "url": "https://acmecloud.ai/docs/rate-limits",
        "title": "API Rate Limits & Throttling"
    },
    {
        "question": "How do you ensure data security and SOC2 compliance?",
        "answer": (
            "AcmeCloud AI is SOC2 Type II certified. All data in transit is encrypted using TLS 1.3, and all data at rest in Supabase is protected with AES-256 encryption. "
            "We strictly uphold a zero-data-retention training policy: customer chat interactions are never used to train or fine-tune public foundation models."
        ),
        "url": "https://acmecloud.ai/security",
        "title": "Security, Compliance & Privacy"
    },
    {
        "question": "How do I embed the chat widget on my website?",
        "answer": (
            "Embedding the widget requires adding a single script tag before the closing </body> tag of your website:\n"
            "<script src='https://cdn.acmecloud.ai/widget.js' async></script>\n"
            "It works seamlessly across Webflow, WordPress, Shopify, Next.js, and static HTML sites."
        ),
        "url": "https://acmecloud.ai/docs/quickstart",
        "title": "Quickstart & Widget Integration"
    },
    {
        "question": "How does human agent handoff work?",
        "answer": (
            "When a user query cannot be resolved from the knowledge base, EmbedRAG detects the confidence drop and offers an immediate fallback to connect with human operators via Slack, Discord webhook, or Zendesk integration."
        ),
        "url": "https://acmecloud.ai/docs/agent-handoff",
        "title": "Human Support Escalation"
    },
    {
        "question": "What vector database and embedding model do you use?",
        "answer": (
            "Our RAG pipeline leverages Supabase PostgreSQL with the pgvector extension and an HNSW cosine index (vector_cosine_ops). "
            "Embeddings are computed using OpenAI's text-embedding-3-small (1536 dimensions) for optimal retrieval accuracy and minimal cost."
        ),
        "url": "https://acmecloud.ai/architecture",
        "title": "RAG Architecture & pgvector"
    },
    {
        "question": "Does EmbedRAG support multiple languages?",
        "answer": (
            "Yes, EmbedRAG supports over 50 languages natively. The LLM detects the visitor's language automatically and responds in the same language while drawing context from your English knowledge base."
        ),
        "url": "https://acmecloud.ai/features/multilingual",
        "title": "Multilingual Support"
    },
    {
        "question": "How does EmbedRAG track OpenAI token usage and costs?",
        "answer": (
            "Every streaming completion captures exact prompt and completion tokens via stream_options={'include_usage': True} and logs the usage together with latency_ms in the Supabase chat_messages table."
        ),
        "url": "https://acmecloud.ai/docs/telemetry",
        "title": "Cost & Latency Telemetry"
    },
    {
        "question": "Can I customize the colors, logo, and starter prompts?",
        "answer": (
            "Yes! You can customize brand primary colors, greeting message, launcher icon, avatar, and quick-starter chips either via data attributes on the script tag or through the developer dashboard."
        ),
        "url": "https://acmecloud.ai/docs/customization",
        "title": "Widget Theming & Customization"
    }
]

PREPACKAGED_DOCS = [
    {
        "title": "FastAPI First Steps & Streaming Guide",
        "url": "https://fastapi.tiangolo.com/tutorial/first-steps/",
        "text": (
            "FastAPI is a modern, fast (high-performance), web framework for building APIs with Python 3.8+ based on standard Python type hints. "
            "FastAPI provides StreamingResponse for Server-Sent Events (SSE) and chunked HTTP transfer encoding. "
            "By pairing StreamingResponse with an asynchronous generator, web applications can stream generative LLM tokens token-by-token with sub-second time-to-first-token. "
            "FastAPI automatically generates interactive OpenAPI documentation at /docs using Swagger UI."
        )
    },
    {
        "title": "Supabase pgvector & HNSW Indexing Guide",
        "url": "https://supabase.com/docs/guides/ai/vector-columns",
        "text": (
            "Supabase pgvector extends PostgreSQL with native vector storage and similarity search. "
            "The HNSW (Hierarchical Navigable Small World) index provides approximate nearest neighbor search with vector_cosine_ops. "
            "HNSW offers high query throughput and sub-10ms lookup times even over hundreds of thousands of document embeddings. "
            "Vector search is performed using stored procedures (PostgreSQL functions) like match_documents using 1 - (embedding <=> query_embedding)."
        )
    },
    {
        "title": "OpenAI Embeddings & Token Usage Telemetry",
        "url": "https://platform.openai.com/docs/guides/embeddings",
        "text": (
            "OpenAI text-embedding-3-small creates high-dimensional 1536-dimensional vector representations of text. "
            "It delivers higher retrieval accuracy at a fraction of the cost of previous embedding models. "
            "When using Chat Completions with stream=True, specifying stream_options={'include_usage': True} delivers exact prompt_tokens, "
            "completion_tokens, and total_tokens inside the final chunk, enabling comprehensive billing and telemetry tracking."
        )
    }
]

DOCUMENTATION_URLS = [
    "https://fastapi.tiangolo.com/tutorial/first-steps/",
    "https://supabase.com/docs/guides/ai/vector-columns",
    "https://platform.openai.com/docs/guides/embeddings"
]


async def seed_knowledge_base():
    logger.info("==================================================")
    logger.info("Starting EmbedRAG Knowledge Base Seeding...")
    logger.info("==================================================")

    # 1. Process FAQs
    logger.info(f"Processing {len(SAAS_FAQS)} core SaaS FAQ items...")
    faq_chunks = process_faqs_into_chunks(SAAS_FAQS)

    # 2. Process URLs
    url_chunks = []
    for doc in PREPACKAGED_DOCS:
        chunks = chunk_text_by_tokens(doc["text"], max_tokens=400, overlap_tokens=40)
        for idx, c in enumerate(chunks):
            url_chunks.append({
                "url": doc["url"],
                "title": doc["title"],
                "content": c,
                "metadata": {"source": "documentation", "chunk_index": idx}
            })

    for url in DOCUMENTATION_URLS:
        try:
            live_chunks = await process_url_into_chunks(url, max_tokens=400, overlap_tokens=40)
            if live_chunks:
                url_chunks.extend(live_chunks[:2])
                logger.info(f"-> Successfully scraped live page: {url}")
        except (httpx.HTTPError, ValueError, TypeError, OSError, RuntimeError) as exc:
            logger.warning(f"Skipping live URL {url}: {exc}")

    all_chunks = faq_chunks + url_chunks
    logger.info(f"Total chunks assembled for indexing: {len(all_chunks)}")

    # 3. High-speed batch embeddings
    logger.info("Computing 1536-dimensional embeddings in batches...")
    texts = [c["content"] for c in all_chunks]
    embeddings = await llm_service.generate_embeddings_batch(texts, batch_size=50)

    for idx, emb in enumerate(embeddings):
        all_chunks[idx]["embedding"] = emb

    # 4. Insert into Supabase / Fallback database
    inserted_count = await db_service.insert_document_chunks(all_chunks)
    logger.info("==================================================")
    logger.info(f"Knowledge Base Seeding Completed! {inserted_count} chunks indexed.")
    logger.info("==================================================")


if __name__ == "__main__":
    asyncio.run(seed_knowledge_base())
