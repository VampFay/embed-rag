import os
from pathlib import Path
from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.exceptions import RequestValidationError
from slowapi.errors import RateLimitExceeded

from app.config import settings
from app.logger import (
    logger,
    RequestIDMiddleware,
    validation_exception_handler,
    rate_limit_exception_handler
)
from app.models import HealthResponse
from app.routers.chat import router as chat_router, limiter
from app.routers.ingest import router as ingest_router
from app.services.database import db_service
from app.services.llm import llm_service

# Initialize FastAPI application
app = FastAPI(
    title="EmbedRAG API",
    version="1.0.0",
    description="Drop-in Website Support Widget with FastAPI Streaming Backend and Supabase pgvector RAG.",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json"
)

# SlowAPI Rate Limiter State
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, rate_limit_exception_handler)
app.add_exception_handler(RequestValidationError, validation_exception_handler)

# Custom Middlewares
app.add_middleware(RequestIDMiddleware)

# Standard compliant CORS handling (disallow allow_credentials with wildcard '*')
allow_creds = False if settings.cors_origins == ["*"] else True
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
    return HealthResponse(
        status="healthy",
        version="1.0.0",
        database_connected=db_service.is_connected,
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
