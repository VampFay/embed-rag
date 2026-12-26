from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from slowapi.errors import RateLimitExceeded

from app.config import settings
from app.logger import (
    RequestIDMiddleware,
    logger,
    rate_limit_exception_handler,
    validation_exception_handler,
)
from app.models import HealthResponse
from app.routers.chat import limiter
from app.routers.chat import router as chat_router
from app.routers.ingest import router as ingest_router
from app.services.database import db_service, fallback_db
from app.services.llm import llm_service
from app.services.scraper import process_faqs_into_chunks


def auto_seed_fallback_if_empty():
    if not fallback_db.documents:
        try:
            from scripts.seed_knowledge import SAAS_FAQS
            faq_chunks = process_faqs_into_chunks(SAAS_FAQS)
            for chunk in faq_chunks:
                chunk["embedding"] = llm_service._mock_embedding(chunk["content"])
            fallback_db.insert_document_chunks(faq_chunks)
            logger.info(f"Auto-seeded in-memory fallback store with {len(faq_chunks)} core knowledge base chunks.")
        except (ImportError, RuntimeError, ValueError, TypeError, KeyError, OSError) as exc:
            logger.warning(f"Startup fallback seeding notice: {exc}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    auto_seed_fallback_if_empty()
    yield


# Initialize FastAPI application
app = FastAPI(
    title="EmbedRAG API",
    version="1.0.0",
    description="Drop-in Website Support Widget with FastAPI Streaming Backend and Supabase pgvector RAG.",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
    lifespan=lifespan
)

# SlowAPI Rate Limiter State
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_exception_handler)
app.add_exception_handler(RequestValidationError, validation_exception_handler)

# Custom Middlewares
app.add_middleware(RequestIDMiddleware)

# Standard compliant CORS handling (disallow allow_credentials with wildcard '*')
allow_creds = settings.cors_origins != ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=allow_creds,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API Routers
app.include_router(chat_router)
app.include_router(ingest_router)


# Base Health Check Endpoint
@app.get(
    "/health",
    response_model=HealthResponse,
    tags=["System"],
    summary="Service Health Check",
    description="Returns connectivity status for Supabase pgvector and the OpenAI LLM service."
)
async def health_check():
    db_ok = await db_service.ping()
    health_status = "healthy" if (db_ok or not settings.is_supabase_configured) else "degraded"
    return HealthResponse(
        status=health_status,
        version="1.0.0",
        database_connected=db_ok,
        llm_connected=llm_service.is_connected,
        vector_store="supabase-pgvector"
    )


# Frontend Mounts
FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def serve_landing_page():
        index_file = FRONTEND_DIR / "index.html"
        if index_file.exists():
            return FileResponse(str(index_file))
        return JSONResponse({"message": "Frontend index.html not found"})
