import asyncio
import secrets

import httpx
from fastapi import APIRouter, Depends, Header, HTTPException, status
from openai import OpenAIError
from postgrest import APIError as PostgrestAPIError

from app.config import settings
from app.logger import logger
from app.models import IngestRequest, IngestResponse
from app.services.database import db_service
from app.services.llm import llm_service
from app.services.scraper import process_faqs_into_chunks, process_url_into_chunks
from supabase import SupabaseException

router = APIRouter(prefix="/api/v1", tags=["Ingestion & Knowledge Base"])


def verify_admin_key(x_api_key: str | None = Header(None, alias="X-API-Key")) -> str:
    """Verifies the X-API-Key header using constant-time byte comparison."""
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing required authentication header: X-API-Key"
        )
    if not secrets.compare_digest(
        x_api_key.encode("utf-8"),
        settings.ADMIN_API_KEY.encode("utf-8"),
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Unauthorized: Invalid X-API-Key provided"
        )
    return x_api_key


@router.post(
    "/ingest",
    response_model=IngestResponse,
    summary="Scrape web pages and ingest FAQs into Supabase pgvector",
    description="Crawls provided URLs and converts FAQ items into semantic embeddings stored with HNSW index in Supabase."
)
async def ingest_knowledge(
    payload: IngestRequest,
    _: str = Depends(verify_admin_key)
) -> IngestResponse:
    all_chunks = []
    urls_processed = 0
    faqs_processed = 0
    failed_urls: list[str] = []

    # 1. Process scraped URLs concurrently with a pooled AsyncClient and bounded concurrency
    if payload.urls:
        semaphore = asyncio.Semaphore(5)

        async with httpx.AsyncClient(timeout=12.0, follow_redirects=False) as client:
            async def fetch_single_url(target_url):
                async with semaphore:
                    url_str = str(target_url)
                    logger.info(f"Ingesting URL: {url_str}")
                    return await process_url_into_chunks(url_str, client=client)

            url_list = list(payload.urls)
            results = await asyncio.gather(*(fetch_single_url(u) for u in url_list), return_exceptions=True)

        for target_url, res in zip(url_list, results, strict=True):
            url_str = str(target_url)
            if isinstance(res, list) and res:
                all_chunks.extend(res)
                urls_processed += 1
            else:
                if isinstance(res, Exception):
                    logger.error(f"URL scraping task failed for {url_str}: {res}")
                failed_urls.append(url_str)

    # 2. Process structured FAQs
    if payload.faqs:
        faq_dicts = [faq.model_dump() for faq in payload.faqs]
        faq_chunks = process_faqs_into_chunks(faq_dicts)
        all_chunks.extend(faq_chunks)
        faqs_processed = len(faq_dicts)

    if not all_chunks:
        return IngestResponse(
            status="no_content",
            chunks_indexed=0,
            urls_processed=urls_processed,
            faqs_processed=faqs_processed,
            failed_urls=failed_urls,
        )

    # 3. High-speed batch embedding generation
    logger.info(f"Generating batch embeddings for {len(all_chunks)} chunks...")
    texts = [c["content"] for c in all_chunks]
    try:
        embeddings = await llm_service.generate_embeddings_batch(texts, batch_size=50)
    except (OpenAIError, httpx.HTTPError, RuntimeError, ValueError, TypeError, OSError) as exc:
        logger.error(f"Embedding generation failed during ingest: {exc}")
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="Failed to generate embeddings from upstream LLM provider."
        ) from exc

    for idx, emb in enumerate(embeddings):
        all_chunks[idx]["embedding"] = emb

    # 4. Save to Supabase pgvector
    try:
        total_inserted = await db_service.insert_document_chunks(all_chunks)
    except (SupabaseException, PostgrestAPIError, httpx.HTTPError, OSError, RuntimeError, ValueError, TypeError, KeyError) as exc:
        logger.error(f"Database insert failed during ingest: {exc}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Database unavailable while indexing document chunks."
        ) from exc

    logger.info(f"Successfully indexed {total_inserted} chunks into database")

    return IngestResponse(
        status="success" if not failed_urls else "partial_success",
        chunks_indexed=total_inserted,
        urls_processed=urls_processed,
        faqs_processed=faqs_processed,
        failed_urls=failed_urls,
    )
