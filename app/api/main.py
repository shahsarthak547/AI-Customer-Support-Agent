import hashlib
import logging
import re
import secrets
import time
from contextlib import asynccontextmanager
from os import getenv

from dotenv import load_dotenv
from fastapi import (Depends, FastAPI, Header, HTTPException, Request, Response,)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address
from starlette.concurrency import run_in_threadpool

from app.api.schemas import (ClassificationResponse, ConversationTurnRequest, ConversationTurnResponse, RetrievalCase, RetrievalResponse, SupportRequest, SupportResponse,)
from app.api.service import SupportAgentService
from src.agent.conversation_state import (
    ConversationClosedError,
    ConversationConflictError,
    ConversationExpiredError,
    ConversationLimitError,
    ConversationNotFoundOrAccessError,
    ConversationPersistenceError,
    ConversationStateError,
)
from src.agent.observability import METRICS, request_id_scope, resolve_request_id

load_dotenv()
logging.basicConfig(
    level=getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)

logger = logging.getLogger(__name__)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")
DEFAULT_MAX_REQUEST_BODY_BYTES = 16384
MAX_API_KEY_LENGTH = 256
MAX_OWNER_HEADER_LENGTH = 128


def _get_max_request_body_bytes() -> int:
    raw = getenv("MAX_REQUEST_BODY_BYTES", "").strip()
    if raw.isdigit():
        val = int(raw)
        if 1024 <= val <= 1_048_576:
            return val
    return DEFAULT_MAX_REQUEST_BODY_BYTES


def _digest_secret(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8", errors="replace")).digest()


def require_api_key(x_api_key: str | None = Header(default=None)):
    expected_key = (getenv("API_KEY") or "").strip()
    if not expected_key:
        METRICS.record_error("auth_not_configured")
        raise HTTPException(
            status_code=503,
            detail="API authentication is not configured.",
        )
    if (
        not isinstance(x_api_key, str)
        or not x_api_key.strip()
        or len(x_api_key) > MAX_API_KEY_LENGTH
        or _CONTROL_CHARS_RE.search(x_api_key)
    ):
        METRICS.record_error("auth_invalid")
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    if not secrets.compare_digest(_digest_secret(x_api_key), _digest_secret(expected_key)):
        METRICS.record_error("auth_invalid")
        raise HTTPException(
            status_code=401,
            detail="Invalid or missing API key.",
            headers={"WWW-Authenticate": "ApiKey"},
        )
    return True


def _rate_limit_handler(request: Request, exc: RateLimitExceeded):
    METRICS.record_error("rate_limit_exceeded")
    req_id = getattr(request.state, "request_id", "-")
    logger.warning(
        "rate_limit_exceeded request_id=%s path=%s",
        req_id,
        request.url.path,
    )
    return _rate_limit_exceeded_handler(request, exc)


limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("Starting Hiver AI Support Agent")
    service = SupportAgentService()
    try:
        service.load()
        logger.info("Support agent loaded successfully")
    except Exception as exc:
        METRICS.record_error("startup_load_failed")
        logger.error(
            "startup_load_failed error_type=%s",
            type(exc).__name__,
        )
    app.state.agent_service = service
    yield
    logger.info("Shutting down Hiver AI Support Agent")


app = FastAPI(
    title="Hiver AI Support Agent",
    description="AI-powered AppleSupport customer support agent",
    version="1.0.0",
    lifespan=lifespan,
)
app.state.limiter = limiter
app.add_exception_handler(
    RateLimitExceeded,
    _rate_limit_handler,
)
allowed_origins = [
    origin.strip()
    for origin in getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    ).split(",")
    if origin.strip() and origin.strip() != "*"
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=[
        "Content-Type",
        "X-API-Key",
        "X-Conversation-Owner",
        "X-Request-ID",
    ],
    expose_headers=[
        "X-Request-ID",
        "X-Conversation-ID",
        "X-Conversation-Status",
    ],
)


def _apply_security_headers(response: Response, request_id: str, path: str) -> None:
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    if path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"


@app.middleware("http")
async def request_logging(request: Request, call_next):
    request_id = resolve_request_id(request.headers.get("X-Request-ID"))
    start_time = time.perf_counter()
    request.state.request_id = request_id

    with request_id_scope(request_id):
        max_bytes = _get_max_request_body_bytes()
        if request.method in {"POST", "PUT", "PATCH"}:
            raw_len = request.headers.get("content-length")
            if raw_len is not None:
                try:
                    content_length = int(raw_len)
                except ValueError:
                    METRICS.record_error("invalid_content_length")
                    resp = JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})
                    _apply_security_headers(resp, request_id, request.url.path)
                    return resp
                if content_length < 0:
                    METRICS.record_error("invalid_content_length")
                    resp = JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})
                    _apply_security_headers(resp, request_id, request.url.path)
                    return resp
                if content_length > max_bytes:
                    METRICS.record_error("payload_too_large")
                    resp = JSONResponse(
                        status_code=413,
                        content={"detail": "Request payload exceeds maximum allowed size."},
                    )
                    _apply_security_headers(resp, request_id, request.url.path)
                    return resp

            chunks: list[bytes] = []
            total_bytes = 0
            async for chunk in request.stream():
                if not chunk:
                    continue
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    METRICS.record_error("payload_too_large")
                    resp = JSONResponse(
                        status_code=413,
                        content={"detail": "Request payload exceeds maximum allowed size."},
                    )
                    _apply_security_headers(resp, request_id, request.url.path)
                    return resp
                chunks.append(chunk)
            request._body = b"".join(chunks)

        try:
            response = await call_next(request)
            duration_ms = round(
                (time.perf_counter() - start_time) * 1000,
                2,
            )
            METRICS.record_http_request(request.url.path, response.status_code, duration_ms)
            logger.info(
                "request_id=%s method=%s path=%s status=%s duration_ms=%s",
                request_id,
                request.method,
                request.url.path,
                response.status_code,
                duration_ms,
            )
            _apply_security_headers(response, request_id, request.url.path)
            return response
        except Exception as exc:
            duration_ms = round(
                (time.perf_counter() - start_time) * 1000,
                2,
            )
            METRICS.record_error("unhandled_error")
            METRICS.record_http_request(request.url.path, 500, duration_ms)
            logger.error(
                "request_id=%s method=%s path=%s status=500 error_type=%s duration_ms=%s",
                request_id,
                request.method,
                request.url.path,
                type(exc).__name__,
                duration_ms,
            )
            resp = JSONResponse(
                status_code=500,
                content={"detail": "Internal server error."},
            )
            _apply_security_headers(resp, request_id, request.url.path)
            return resp
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "hiver-ai-support-agent",
    }
@app.get("/ready")
def readiness(request: Request):
    service = getattr(
        request.app.state,
        "agent_service",
        None,
    )
    if service is None or not service.loaded:
        raise HTTPException(
            status_code=503,
            detail="Support agent is not ready.",
        )
    return {
        "status": "ready",
        "service": "hiver-ai-support-agent",
    }
@app.get(
    "/api/v1/intents",
    dependencies=[Depends(require_api_key)],
)
@limiter.limit("60/minute")
async def intents(request: Request):
    return {
        "intents": [
            "battery_charging",
            "keyboard_text_input",
            "connectivity",
            "apple_id_account",
            "messaging",
            "apple_app_service",
            "photos_media",
            "purchase_payment_order",
            "software_update",
            "device_performance",
        ]
    }
@app.post(
    "/api/v1/classify",
    response_model=ClassificationResponse,
    dependencies=[Depends(require_api_key)],
)
@limiter.limit("30/minute")
async def classify(request: Request, payload: SupportRequest):
    service = _get_ready_service(request)
    try:
        intent, confidence = await run_in_threadpool(
            service.classify,
            payload.message,
        )

        return ClassificationResponse(
            message=payload.message,
            intent=intent,
            confidence=confidence,
        )
    except FileNotFoundError as exc:
        METRICS.record_error("service_unavailable")
        logger.error(
            "Classification artifact unavailable | request_id=%s | error_type=%s",
            request.state.request_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="Support agent is not ready.",
        ) from exc
    except Exception as exc:
        METRICS.record_error("classification_error")
        logger.error(
            "Classification failed | request_id=%s | error_type=%s",
            request.state.request_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=500,
            detail="Classification failed. Please try again.",
        )
@app.post(
    "/api/v1/retrieve",
    response_model=RetrievalResponse,
    dependencies=[Depends(require_api_key)],
)
@limiter.limit("20/minute")
async def retrieve(request: Request, payload: SupportRequest):
    service = _get_ready_service(request)
    try:
        cases = await run_in_threadpool(
            service.retrieve,
            payload.message,
        )

        return RetrievalResponse(
            message=payload.message,
            cases=[
                RetrievalCase(**case)
                for case in cases
            ],
        )
    except FileNotFoundError as exc:
        METRICS.record_error("service_unavailable")
        logger.error(
            "Retrieval artifact unavailable | request_id=%s | error_type=%s",
            request.state.request_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=503,
            detail="Support agent is not ready.",
        ) from exc
    except Exception as exc:
        METRICS.record_error("retrieval_error")
        logger.error(
            "Retrieval failed | request_id=%s | error_type=%s",
            request.state.request_id,
            type(exc).__name__,
        )

        raise HTTPException(
            status_code=500,
            detail="Historical case retrieval failed.",
        )
def _get_ready_service(request: Request) -> SupportAgentService:
    service = getattr(request.app.state, "agent_service", None)
    if service is None:
        METRICS.record_error("service_unavailable")
        raise HTTPException(status_code=503, detail="Support agent is not ready.")
    return service


def _resolve_effective_owner(payload_owner: str | None, header_owner: str | None) -> str | None:
    clean_header: str | None = None
    if header_owner is not None:
        if _CONTROL_CHARS_RE.search(header_owner) or len(header_owner) > MAX_OWNER_HEADER_LENGTH:
            METRICS.record_error("invalid_owner_header")
            raise HTTPException(status_code=400, detail="Invalid X-Conversation-Owner header.")
        clean_header = header_owner.strip()
        if not clean_header:
            METRICS.record_error("invalid_owner_header")
            raise HTTPException(status_code=400, detail="Invalid X-Conversation-Owner header.")
    if payload_owner is not None and clean_header is not None and payload_owner != clean_header:
        METRICS.record_error("conflicting_owner")
        raise HTTPException(status_code=400, detail="Conflicting conversation owner identifiers.")
    return payload_owner if payload_owner is not None else clean_header


def _raise_conversation_http_error(exc: ConversationStateError) -> None:
    if isinstance(exc, ConversationNotFoundOrAccessError):
        METRICS.record_error("conversation_not_found_or_access")
        raise HTTPException(status_code=404, detail="Conversation not found or inaccessible.") from exc
    if isinstance(exc, ConversationExpiredError):
        METRICS.record_error("conversation_expired")
        raise HTTPException(status_code=410, detail="Conversation has expired. Please start a new request.") from exc
    if isinstance(exc, ConversationClosedError):
        METRICS.record_error("conversation_closed")
        raise HTTPException(status_code=409, detail="Conversation is already closed and cannot accept further turns.") from exc
    if isinstance(exc, ConversationConflictError):
        METRICS.record_error("conversation_conflict")
        raise HTTPException(status_code=409, detail="Concurrent conversation update or idempotency conflict. Please retry.") from exc
    if isinstance(exc, ConversationLimitError):
        METRICS.record_error("conversation_limit")
        raise HTTPException(status_code=429, detail="Conversation message limit exceeded.") from exc
    if isinstance(exc, ConversationPersistenceError):
        METRICS.record_error("persistence_error")
        raise HTTPException(status_code=503, detail="Conversation storage is temporarily unavailable. Please try again.") from exc
    METRICS.record_error("conversation_invalid")
    raise HTTPException(status_code=400, detail="Invalid conversation request.") from exc


@app.post(
    "/api/v1/support",
    response_model=SupportResponse,
    dependencies=[Depends(require_api_key)],
)
@limiter.limit("10/minute")
async def support(
    request: Request,
    payload: SupportRequest,
    response: Response,
    x_conversation_owner: str | None = Header(default=None),
):
    service = _get_ready_service(request)
    effective_owner = _resolve_effective_owner(payload.owner_id, x_conversation_owner)
    use_stateful = any(
        val is not None
        for val in (payload.conversation_id, effective_owner, payload.idempotency_key)
    )
    try:
        if use_stateful:
            result = await run_in_threadpool(
                service.process_turn,
                payload.message,
                conversation_id=payload.conversation_id,
                owner_id=effective_owner,
                idempotency_key=payload.idempotency_key,
            )
            if result.get("conversation_id"):
                response.headers["X-Conversation-ID"] = result["conversation_id"]
            if result.get("conversation_status"):
                response.headers["X-Conversation-Status"] = result["conversation_status"]
        else:
            result = await run_in_threadpool(
                service.process,
                payload.message,
            )

        return SupportResponse(**{k: result[k] for k in SupportResponse.model_fields})
    except ConversationStateError as exc:
        logger.warning(
            "Conversation state rejected | request_id=%s | error_type=%s",
            request.state.request_id,
            type(exc).__name__,
        )
        _raise_conversation_http_error(exc)
    except FileNotFoundError as exc:
        METRICS.record_error("service_unavailable")
        logger.error(
            "Support artifact unavailable | request_id=%s | error_type=%s",
            request.state.request_id,
            type(exc).__name__,
        )
        raise HTTPException(status_code=503, detail="Support agent is not ready.") from exc
    except Exception as exc:
        METRICS.record_error("support_processing_error")
        logger.error(
            "Support processing failed | request_id=%s | error_type=%s",
            request.state.request_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=500,
            detail="Support processing failed. Please try again.",
        )


@app.post(
    "/api/v1/support/conversations",
    response_model=ConversationTurnResponse,
    dependencies=[Depends(require_api_key)],
)
@limiter.limit("10/minute")
async def support_conversation_turn(
    request: Request,
    payload: ConversationTurnRequest,
    response: Response,
    x_conversation_owner: str | None = Header(default=None),
):
    service = _get_ready_service(request)
    effective_owner = _resolve_effective_owner(payload.owner_id, x_conversation_owner)
    try:
        result = await run_in_threadpool(
            service.process_turn,
            payload.message,
            conversation_id=payload.conversation_id,
            owner_id=effective_owner,
            idempotency_key=payload.idempotency_key,
        )
        response.headers["X-Conversation-ID"] = result["conversation_id"]
        response.headers["X-Conversation-Status"] = result["conversation_status"]
        return ConversationTurnResponse(
            **{k: result[k] for k in ConversationTurnResponse.model_fields}
        )
    except ConversationStateError as exc:
        logger.warning(
            "Conversation turn rejected | request_id=%s | error_type=%s",
            request.state.request_id,
            type(exc).__name__,
        )
        _raise_conversation_http_error(exc)
    except FileNotFoundError as exc:
        METRICS.record_error("service_unavailable")
        logger.error(
            "Conversation artifact unavailable | request_id=%s | error_type=%s",
            request.state.request_id,
            type(exc).__name__,
        )
        raise HTTPException(status_code=503, detail="Support agent is not ready.") from exc
    except Exception as exc:
        METRICS.record_error("conversation_turn_error")
        logger.error(
            "Conversation turn processing failed | request_id=%s | error_type=%s",
            request.state.request_id,
            type(exc).__name__,
        )
        raise HTTPException(
            status_code=500,
            detail="Support processing failed. Please try again.",
        )