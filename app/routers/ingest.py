import secrets
from typing import Optional
from fastapi import APIRouter, Header, HTTPException, status, Depends
from app.config import settings
from app.logger import logger
from app.models import IngestRequest, IngestResponse
from app.services.scraper import process_url_into_chunks, process_faqs_into_chunks
from app.services.llm import llm_service
from app.services.database import db_service

router = APIRouter(prefix="/api/v1", tags=["Ingestion & Knowledge Base"])


def verify_admin_key(x_api_key: Optional[str] = Header(None, alias="X-API-Key")) -> str:
    """Verifies the X-API-Key header using constant-time comparison."""
    if not x_api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing required authentication header: X-API-Key"
        )
    if not secrets.compare_digest(x_api_key, settings.ADMIN_API_KEY):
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

    # 1. Process scraped URLs
    if payload.urls:
        for url in payload.urls:
            url_str = str(url)
            logger.info(f"Ingesting URL: {url_str}")
            chunks = await process_url_into_chunks(url_str)
            if chunks:
                all_chunks.extend(chunks)
                urls_processed += 1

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
            faqs_processed=faqs_processed
        )

    # 3. High-speed batch embedding generation
    logger.info(f"Generating batch embeddings for {len(all_chunks)} chunks...")
    texts = [c["content"] for c in all_chunks]
    embeddings = await llm_service.generate_embeddings_batch(texts, batch_size=50)

    for idx, emb in enumerate(embeddings):
        all_chunks[idx]["embedding"] = emb

    # 4. Save to Supabase pgvector
    total_inserted = await db_service.insert_document_chunks(all_chunks)
    logger.info(f"Successfully indexed {total_inserted} chunks into database")

    return IngestResponse(
        status="success",
        chunks_indexed=total_inserted,
        urls_processed=urls_processed,
        faqs_processed=faqs_processed
    )
