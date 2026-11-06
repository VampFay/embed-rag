import logging
import sys
import uuid
import time
from typing import Callable
from fastapi import Request, Response, status
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.middleware.base import BaseHTTPMiddleware


class StructuredFormatter(logging.Formatter):
    """Custom formatter outputting structured log lines with timestamps and levels."""
    def format(self, record: logging.LogRecord) -> str:
        timestamp = self.formatTime(record, self.datefmt or "%Y-%m-%d %H:%M:%S")
        req_id = getattr(record, "request_id", "-")
        return f"[{timestamp}] [{record.levelname:<7}] [req:{req_id}] {record.name}: {record.getMessage()}"


def setup_logger(name: str = "embed_rag", level: str = "INFO") -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(StructuredFormatter())
        logger.addHandler(handler)
    logger.propagate = False
    return logger


logger = setup_logger()


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Middleware attaching a unique request ID and measuring end-to-end request duration."""
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        req_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())[:8]
        request.state.request_id = req_id
        start_time = time.perf_counter()

        try:
            response = await call_next(request)
            duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
            response.headers["X-Request-ID"] = req_id
            response.headers["X-Response-Time-Ms"] = str(duration_ms)

            # Avoid spamming logs for static assets
            if not request.url.path.startswith("/static"):
                logger.info(
                    f"{request.method} {request.url.path} -> {response.status_code} ({duration_ms}ms)",
                    extra={"request_id": req_id}
                )
            return response
        except Exception as exc:
            duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
            logger.exception(
                f"Unhandled error processing {request.method} {request.url.path} ({duration_ms}ms): {str(exc)}",
                extra={"request_id": req_id}
            )
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={
                    "error": "InternalServerError",
                    "message": "An unexpected error occurred. Please contact support if the issue persists.",
                    "request_id": req_id,
                },
                headers={"X-Request-ID": req_id}
            )


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    req_id = getattr(request.state, "request_id", "unknown")
    logger.warning(
        f"Validation error on {request.method} {request.url.path}: {exc.errors()}",
        extra={"request_id": req_id}
    )
    # Using integer 422 to avoid starlette deprecation warning
    return JSONResponse(
        status_code=422,
        content={
            "error": "ValidationError",
            "message": "The request body or parameters failed validation.",
            "details": exc.errors(),
            "request_id": req_id
        },
        headers={"X-Request-ID": req_id}
    )


async def rate_limit_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    req_id = getattr(request.state, "request_id", "unknown")
    logger.warning(
        f"Rate limit exceeded on {request.method} {request.url.path} from client {request.client.host if request.client else 'unknown'}",
        extra={"request_id": req_id}
    )
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        content={
            "error": "RateLimitExceeded",
            "message": "Too many requests. Please slow down and try again shortly.",
            "request_id": req_id
        },
        headers={
            "X-Request-ID": req_id,
            "Retry-After": "60"
        }
    )
