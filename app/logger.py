import logging
import re
import sys
import time
import uuid
from collections.abc import Callable

from fastapi import Request, Response, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

REQUEST_ID_PATTERN = re.compile(r"^[A-Za-z0-9._-]{1,64}$")

SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
}


def sanitize_request_id(raw_req_id: str | None) -> str:
    """Validates inbound X-Request-ID to prevent log injection and header abuse."""
    if raw_req_id and REQUEST_ID_PATTERN.fullmatch(raw_req_id):
        return raw_req_id
    return str(uuid.uuid4())[:8]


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
    """Middleware attaching a sanitized request ID, security headers, and timing."""
    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        req_id = sanitize_request_id(request.headers.get("X-Request-ID"))
        request.state.request_id = req_id
        start_time = time.perf_counter()

        try:
            response = await call_next(request)
            duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
            response.headers["X-Request-ID"] = req_id
            response.headers["X-Response-Time-Ms"] = str(duration_ms)
            for header_name, header_value in SECURITY_HEADERS.items():
                response.headers.setdefault(header_name, header_value)

            # Avoid spamming logs for static assets
            if not request.url.path.startswith("/static"):
                logger.info(
                    f"{request.method} {request.url.path} -> {response.status_code} ({duration_ms}ms)",
                    extra={"request_id": req_id}
                )
            return response
        except Exception:
            duration_ms = round((time.perf_counter() - start_time) * 1000, 2)
            logger.exception(
                f"Unhandled error processing {request.method} {request.url.path} ({duration_ms}ms)",
                extra={"request_id": req_id}
            )
            return JSONResponse(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                content={
                    "error": "InternalServerError",
                    "message": "An unexpected error occurred. Please contact support if the issue persists.",
                    "request_id": req_id,
                },
                headers={"X-Request-ID": req_id, **SECURITY_HEADERS}
            )


async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    req_id = getattr(request.state, "request_id", "unknown")
    safe_errors = [
        {"loc": err.get("loc"), "msg": err.get("msg"), "type": err.get("type")}
        for err in exc.errors()
    ]
    logger.warning(
        f"Validation error on {request.method} {request.url.path}: {safe_errors}",
        extra={"request_id": req_id}
    )
    return JSONResponse(
        status_code=422,
        content={
            "error": "ValidationError",
            "message": "The request body or parameters failed validation.",
            "details": safe_errors,
            "request_id": req_id
        },
        headers={"X-Request-ID": req_id, **SECURITY_HEADERS}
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
            "Retry-After": "60",
            **SECURITY_HEADERS
        }
    )
