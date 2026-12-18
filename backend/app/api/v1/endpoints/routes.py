import json
import hashlib
import logging
import math
import os
import re
import time
import zipfile
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import httpx
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy import inspect, select, text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError
from sqlalchemy.orm import Session

from ....core.rate_limit import check_rate_limit
from ....core.config import (
    ACCESS_TOKEN_MINUTES,
    ALLOWED_ORIGINS,
    AUDIO_RETENTION_DAYS,
    ANTHROPIC_API_KEY,
    BOOTSTRAP_ADMIN_EMAIL,
    DATA_DIR,
    DEEPGRAM_API_KEY,
    DEEPGRAM_LANGUAGE,
    DEEPGRAM_MODEL,
    DEEPGRAM_SMART_FORMAT,
    EMBEDDING_DIMENSIONS,
    EMBEDDING_PROVIDER,
    EXPORT_DIR,
    GOOGLE_API_KEY,
    GROQ_API_KEY,
    GROQ_MODEL,
    LLM_MODEL,
    LLM_PROVIDER,
    MAX_AUDIO_BYTES,
    MCP_SERVERS_JSON,
    OPENAI_API_KEY,
    OPENAI_TRANSCRIPTION_MODEL,
    UPLOAD_DIR,
)
from ....core.storage import decrypt_secret, encrypt_secret, mask_api_key
from ....infrastructure.database.session import Base, SessionLocal, engine, get_db
from ....infrastructure.database.models import (
    AuditEvent,
    Conversation,
    IdempotencyRecord,
    Job,
    Memory,
    Message,
    Recording,
    SystemSetting,
    TokenSession,
    Transcript,
    UsageEvent,
    User,
    utc_now,
)
from ....modules.embeddings.service import (
    active_embedding_model_name,
    active_embedding_provider,
    build_memory_embedding_text,
    embed_text,
    is_local_embedding_provider,
)
from ....modules.llm_providers.base import ProviderFailure, strip_json_fences, use_provider_api_keys, use_stt_provider_override
from ....modules.llm_providers.orchestrator import generate_text
from ....modules.memory.service import extract_memories
from ....modules.retrieval.reranker import rerank_candidates
from ....modules.transcription.service import GROQ_TRANSCRIPTION_MODEL, resolved_asr_provider, transcribe_audio
from ....workers.queue import enqueue_job
from ..schemas import (
    ConsentRequest,
    AgentApprovalRequest,
    AgentRunRequest,
    ConversationCreate,
    LoginRequest,
    MemoryCreate,
    MemoryPatch,
    ProcessRequest,
    ProviderConfigUpdate,
    QuestionRequest,
    RegisterRequest,
    RecordingCreate,
    RecordingUpdateRequest,
    SearchRequest,
    UserProviderConfigUpdate,
    UserSttConfigUpdate,
)
from ....core.security import bearer, create_access_token, current_user, decode_access_token, hash_password, verify_password

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger("memo.api")
SUPPORTED_AUDIO_TYPES = {
    "audio/aac",
    "audio/flac",
    "audio/m4a",
    "audio/mp3",
    "audio/mp4",
    "audio/mpeg",
    "audio/ogg",
    "audio/opus",
    "audio/vnd.wave",
    "audio/wav",
    "audio/wave",
    "audio/webm",
    "audio/x-m4a",
    "audio/x-wav",
    "video/mp4",
    "video/webm",
}
ALLOWED_MEMORY_TYPES = {"episodic", "semantic", "task", "entity", "contextual"}
_RATE_LIMIT_HITS: dict[tuple[str, str], list[float]] = {}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    EXPORT_DIR.mkdir(parents=True, exist_ok=True)
    if engine.dialect.name == "postgresql":
        with engine.begin() as connection:
            connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    Base.metadata.create_all(bind=engine)
    _upgrade_schema_columns()
    with engine.begin() as connection:
        connection.execute(
            text("CREATE INDEX IF NOT EXISTS ix_recordings_audio_uploaded_at ON recordings (audio_uploaded_at)")
        )
    if engine.dialect.name == "postgresql":
        with engine.begin() as connection:
            connection.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_memories_embedding_cosine "
                    "ON memories USING ivfflat (embedding vector_cosine_ops) WITH (lists = 100)"
                )
            )
            connection.execute(
                text(
                    "CREATE INDEX IF NOT EXISTS ix_memories_tsvector "
                    "ON memories USING gin (to_tsvector('simple', coalesce(title,'') || ' ' || coalesce(summary,'') || ' ' || coalesce(content,'')))"
                )
            )
    yield


app = FastAPI(title="Memo Personal Memory API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["Authorization", "Content-Type", "X-Request-ID", "Idempotency-Key"],
)


def _upgrade_schema_columns() -> None:
    recording_columns = {column["name"] for column in inspect(engine).get_columns("recordings")}
    recording_column_types = {
        "started_at": "TIMESTAMP WITH TIME ZONE" if engine.dialect.name == "postgresql" else "DATETIME",
        "audio_uploaded_at": "TIMESTAMP WITH TIME ZONE" if engine.dialect.name == "postgresql" else "DATETIME",
        "audio_metadata": "JSON",
    }
    memory_columns = {column["name"] for column in inspect(engine).get_columns("memories")}
    job_columns = {column["name"] for column in inspect(engine).get_columns("jobs")}
    memory_column_types = {
        "source_segment_ids": "JSON NOT NULL DEFAULT '[]'",
        "source_start_time": "FLOAT",
        "source_end_time": "FLOAT",
        "embedding_status": "VARCHAR(24) NOT NULL DEFAULT 'pending'",
    }
    job_column_types = {"retry_count": "INTEGER NOT NULL DEFAULT 0"}
    missing_recording = [
        (name, column_type)
        for name, column_type in recording_column_types.items()
        if name not in recording_columns
    ]
    missing_memory = [
        (name, column_type)
        for name, column_type in memory_column_types.items()
        if name not in memory_columns
    ]
    missing_jobs = [
        (name, column_type)
        for name, column_type in job_column_types.items()
        if name not in job_columns
    ]
    if not missing_recording and not missing_memory and not missing_jobs:
        return
    with engine.begin() as connection:
        for name, column_type in missing_recording:
            connection.execute(text(f"ALTER TABLE recordings ADD COLUMN {name} {column_type}"))
        if "audio_uploaded_at" in {name for name, _ in missing_recording}:
            connection.execute(
                text("UPDATE recordings SET audio_uploaded_at = created_at WHERE audio_path IS NOT NULL")
            )
        for name, column_type in missing_memory:
            connection.execute(text(f"ALTER TABLE memories ADD COLUMN {name} {column_type}"))
        for name, column_type in missing_jobs:
            connection.execute(text(f"ALTER TABLE jobs ADD COLUMN {name} {column_type}"))
        if "embedding_status" in {name for name, _ in missing_memory}:
            connection.execute(
                text("UPDATE memories SET embedding_status = 'indexed' WHERE embedding IS NOT NULL")
            )


def _rate_limit_policy(method: str, path: str) -> tuple[str, int, int]:
    if method == "POST" and path == "/api/v1/auth/login":
        return "login", 10, 60
    if method == "POST" and path == "/api/v1/auth/register":
        return "register", 10, 60
    if method == "PUT" and path.startswith("/api/v1/recordings/") and path.endswith("/audio"):
        return "audio_upload", 30, 3600
    if method == "POST" and path.startswith("/api/v1/recordings/") and path.endswith("/process"):
        return "audio_process", 10, 60
    if method == "POST" and path == "/api/v1/memories/search":
        return "memory_search", 60, 60
    if method == "POST" and path.startswith("/api/v1/conversations/") and path.endswith("/messages"):
        return "chat", 20, 60
    if method == "POST" and path == "/api/v1/agent/runs":
        return "agent_run", 10, 60
    if method == "POST" and path == "/api/v1/exports":
        return "export", 5, 3600
    if method == "DELETE" and path == "/api/v1/users/me/data":
        return "delete_user_data", 1, 3600
    return "general", 120, 60


def _rate_limit_retry_after(client_id: str, bucket: str, limit: int, window: int) -> int | None:
    return check_rate_limit(client_id, bucket, limit, window, fallback_hits=_RATE_LIMIT_HITS)


@app.middleware("http")
async def attach_request_id(request: Request, call_next):
    request_id = request.headers.get("X-Request-ID", "")[:100] or str(uuid4())
    request.state.request_id = request_id
    bucket, limit, window = _rate_limit_policy(request.method, request.url.path)
    retry_after = _rate_limit_retry_after(request.client.host if request.client else "unknown", bucket, limit, window)
    if retry_after is not None:
        response = JSONResponse(
            status_code=429,
            content={
                "success": False,
                "error": {
                    "code": "RATE_LIMIT_EXCEEDED",
                    "message": "Too many requests. Retry after the indicated interval.",
                    "request_id": request_id,
                },
            },
            headers={"Retry-After": str(retry_after)},
        )
    else:
        response = await call_next(request)
    response.headers["X-Request-ID"] = request_id
    return response


@app.exception_handler(HTTPException)
async def http_error_handler(request: Request, error: HTTPException):
    detail = error.detail if isinstance(error.detail, dict) else {"code": "REQUEST_FAILED", "message": str(error.detail)}
    return JSONResponse(
        status_code=error.status_code,
        content={
            "success": False,
            "error": {**detail, "request_id": getattr(request.state, "request_id", None)},
        },
        headers=error.headers,
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request: Request, _error: RequestValidationError):
    return JSONResponse(
        status_code=422,
        content={
            "success": False,
            "error": {
                "code": "REQUEST_VALIDATION_FAILED",
                "message": "The request did not match the required schema.",
                "request_id": getattr(request.state, "request_id", None),
            },
        },
    )


@app.exception_handler(ProviderFailure)
async def provider_error_handler(request: Request, error: ProviderFailure):
    return JSONResponse(
        status_code=503,
        content={
            "success": False,
            "error": {
                "code": error.code,
                "message": str(error),
                "request_id": getattr(request.state, "request_id", None),
            },
        },
    )


@app.exception_handler(SQLAlchemyError)
async def database_error_handler(request: Request, error: SQLAlchemyError):
    logger.exception("Database error while handling %s %s: %s", request.method, request.url.path, error)
    return JSONResponse(
        status_code=503,
        content={
            "success": False,
            "error": {
                "code": "DATABASE_UNAVAILABLE",
                "message": "The database is temporarily busy or unavailable. Please retry in a moment.",
                "request_id": getattr(request.state, "request_id", None),
            },
        },
    )


@app.exception_handler(Exception)
async def unhandled_error_handler(request: Request, error: Exception):
    logger.exception("Unhandled error while handling %s %s: %s", request.method, request.url.path, error)
    return JSONResponse(
        status_code=500,
        content={
            "success": False,
            "error": {
                "code": "INTERNAL_SERVER_ERROR",
                "message": "An unexpected server error occurred.",
                "request_id": getattr(request.state, "request_id", None),
            },
        },
    )


def success(data: Any, message: str | None = None, code: int = 200) -> JSONResponse:
    body: dict[str, Any] = {"success": True, "data": data}
    if message:
        body["message"] = message
    return JSONResponse(status_code=code, content=body)


def iso(value: datetime | None) -> str | None:
    if value is None:
        return None
    if value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value.isoformat()


def _http_error(code: str, message: str, status_code: int) -> HTTPException:
    return HTTPException(status_code=status_code, detail={"code": code, "message": message})


def _pagination_offset(page_size: int, page_token: str | None) -> int:
    if page_size < 1 or page_size > 100:
        raise _http_error("INVALID_PAGE_SIZE", "page_size must be between 1 and 100.", 422)
    try:
        offset = int(page_token or "0")
    except ValueError as error:
        raise _http_error("INVALID_PAGE_TOKEN", "page_token must be a non-negative integer.", 422) from error
    if offset < 0:
        raise _http_error("INVALID_PAGE_TOKEN", "page_token must be a non-negative integer.", 422)
    return offset


def _pagination_result(items: list[Any], page_size: int, offset: int) -> dict[str, Any]:
    has_more = len(items) > page_size
    return {
        "items": items[:page_size],
        "pagination": {
            "page_size": page_size,
            "next_page_token": str(offset + page_size) if has_more else None,
            "has_more": has_more,
        },
    }


def _date_range_filters(from_date: datetime | None, to_date: datetime | None, column: Any) -> list[Any]:
    if from_date is not None and from_date.tzinfo is None:
        raise _http_error("INVALID_DATE_RANGE", "from_date must include a timezone.", 422)
    if to_date is not None and to_date.tzinfo is None:
        raise _http_error("INVALID_DATE_RANGE", "to_date must include a timezone.", 422)
    if from_date is not None and to_date is not None and from_date > to_date:
        raise _http_error("INVALID_DATE_RANGE", "from_date must be earlier than or equal to to_date.", 422)
    filters = []
    if from_date is not None:
        filters.append(column >= from_date)
    if to_date is not None:
        filters.append(column <= to_date)
    return filters


def _begin_idempotency(
    db: Session,
    user_id: str,
    operation: str,
    key: str | None,
    request_data: dict[str, Any],
) -> tuple[IdempotencyRecord | None, JSONResponse | None]:
    if key is None:
        return None, None
    if not key.strip() or len(key) > 255:
        raise _http_error("INVALID_IDEMPOTENCY_KEY", "Idempotency-Key must contain 1 to 255 characters.", 422)
    request_hash = hashlib.sha256(
        json.dumps(request_data, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()
    now = utc_now()
    record = db.scalar(
        select(IdempotencyRecord).where(
            IdempotencyRecord.user_id == user_id,
            IdempotencyRecord.operation == operation,
            IdempotencyRecord.key == key,
        )
    )
    if record is not None:
        expires_at = record.expires_at
        if expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if expires_at <= now:
            db.delete(record)
            db.commit()
        else:
            if record.request_hash != request_hash:
                raise _http_error("IDEMPOTENCY_KEY_REUSED", "This Idempotency-Key was already used for a different request.", 409)
            if record.response_data is None:
                raise _http_error("IDEMPOTENCY_REQUEST_IN_PROGRESS", "A request with this Idempotency-Key is still processing.", 409)
            return None, success(record.response_data, code=record.response_status or 202)
    record = IdempotencyRecord(
        user_id=user_id,
        operation=operation,
        key=key,
        request_hash=request_hash,
        expires_at=now + timedelta(hours=24),
    )
    db.add(record)
    try:
        db.commit()
    except IntegrityError:
        db.rollback()
        record = db.scalar(
            select(IdempotencyRecord).where(
                IdempotencyRecord.user_id == user_id,
                IdempotencyRecord.operation == operation,
                IdempotencyRecord.key == key,
            )
        )
        if record is None:
            raise
        if record.request_hash != request_hash:
            raise _http_error("IDEMPOTENCY_KEY_REUSED", "This Idempotency-Key was already used for a different request.", 409)
        if record.response_data is None:
            raise _http_error("IDEMPOTENCY_REQUEST_IN_PROGRESS", "A request with this Idempotency-Key is still processing.", 409)
        return None, success(record.response_data, code=record.response_status or 202)
    db.refresh(record)
    return record, None


def _finish_idempotency(db: Session, record: IdempotencyRecord | None, data: dict[str, Any], status_code: int) -> None:
    if record is None:
        return
    record.response_data = data
    record.response_status = status_code
    db.commit()


def _record_audit_event(
    db: Session,
    user_id: str | None,
    event_type: str,
    resource_type: str,
    resource_id: str | None = None,
    details: dict[str, Any] | None = None,
) -> None:
    db.add(
        AuditEvent(
            user_id=user_id,
            event_type=event_type,
            resource_type=resource_type,
            resource_id=resource_id,
            details=details or {},
        )
    )
    db.commit()


def _release_idempotency(db: Session, record: IdempotencyRecord | None) -> None:
    if record is None:
        return
    db.delete(record)
    db.commit()


def _user_view(user: User) -> dict[str, Any]:
    return {
        "user_id": user.id,
        "email": user.email,
        "status": "active",
        "role": user.role,
        "external_processing_consent": user.external_processing_consent,
    }


def _recording_view(recording: Recording) -> dict[str, Any]:
    expires_at = (
        recording.audio_uploaded_at + timedelta(days=AUDIO_RETENTION_DAYS)
        if recording.audio_uploaded_at
        else None
    )
    transcript = recording.transcript
    return {
        "recording_id": recording.id,
        "title": recording.title,
        "source_type": recording.source_type,
        "status": recording.status,
        "started_at": iso(recording.started_at),
        "audio_uploaded_at": iso(recording.audio_uploaded_at),
        "audio_expires_at": iso(expires_at),
        "created_at": iso(recording.created_at),
        "duration_seconds": recording.duration_seconds,
        "file_size": recording.file_size,
        "has_audio": bool(recording.audio_path),
        "has_transcript": transcript is not None,
        "transcript_language": transcript.language if transcript else None,
        "transcript_preview": (
            transcript.full_text[:140]
            if transcript and transcript.full_text
            else None
        ),
        "audio_metadata": recording.audio_metadata or {},
    }


def _memory_view(memory: Memory) -> dict[str, Any]:
    return {
        "memory_id": memory.id,
        "memory_type": memory.memory_type,
        "title": memory.title,
        "content": memory.content,
        "summary": memory.summary,
        "topics": memory.topics or [],
        "entities": memory.entities or [],
        "decisions": memory.decisions or [],
        "action_items": memory.action_items or [],
        "source": {
            "recording_id": memory.recording_id,
            "transcript_id": memory.transcript_id,
            "segment_ids": memory.source_segment_ids or [],
            "start_time": memory.source_start_time,
            "end_time": memory.source_end_time,
        },
        "embedding_status": memory.embedding_status,
        "created_at": iso(memory.created_at),
        "updated_at": iso(memory.updated_at),
    }


def _job_view(job: Job) -> dict[str, Any]:
    error = None
    if job.error_code:
        error = {"code": job.error_code, "message": job.error_message or "The operation failed."}
    result = dict(job.result) if job.result else None
    if result:
        result.pop("download_path", None)
    return {
        "job_id": job.id,
        "job_type": job.job_type,
        "status": job.status,
        "progress": job.progress,
        "retry_count": job.retry_count,
        "created_at": iso(job.created_at),
        "completed_at": iso(job.completed_at),
        "error": error,
        "result": result,
    }


def _require_external_consent(user: User) -> None:
    if not user.external_processing_consent:
        raise _http_error(
            "EXTERNAL_PROCESSING_CONSENT_REQUIRED",
            "Enable external AI processing consent in Settings before sending personal content to a provider.",
            403,
        )


LLM_PROVIDERS = ("groq", "google", "openai", "anthropic")
STT_PROVIDERS = ("deepgram", "groq", "openai")


def _default_model_for_provider(provider: str) -> str:
    if provider == "groq":
        return GROQ_MODEL
    if provider == "google":
        return "gemini-2.5-flash"
    if provider == "openai":
        return LLM_MODEL if LLM_PROVIDER == "openai" and LLM_MODEL else "gpt-4o-mini"
    if provider == "anthropic":
        return "claude-sonnet-4-5"
    return LLM_MODEL


def _default_stt_model_for_provider(provider: str) -> str:
    if provider == "deepgram":
        return DEEPGRAM_MODEL
    if provider == "groq":
        return GROQ_TRANSCRIPTION_MODEL
    if provider == "openai":
        return OPENAI_TRANSCRIPTION_MODEL
    return DEEPGRAM_MODEL


def _user_llm_setting_key(user_id: str) -> str:
    return f"user_llm:{user_id}"


def _user_stt_setting_key(user_id: str) -> str:
    return f"user_stt:{user_id}"


def _decrypt_provider_keys(
    db: Session | None,
    setting_key: str,
    user_id: str | None,
    allowed_providers: tuple[str, ...],
) -> dict[str, str]:
    if db is None or not user_id:
        return {}
    setting = db.get(SystemSetting, setting_key)
    if not setting or not isinstance(setting.value, dict):
        return {}
    raw_keys = setting.value.get("encrypted_keys")
    if not isinstance(raw_keys, dict):
        return {}
    keys: dict[str, str] = {}
    for prov, enc_val in raw_keys.items():
        if prov in allowed_providers and isinstance(enc_val, str) and enc_val.strip():
            try:
                decrypted = decrypt_secret(enc_val.strip()).strip()
                if decrypted:
                    keys[prov] = decrypted
            except ValueError:
                logger.warning("Ignoring undecryptable API key for user %s provider %s.", user_id, prov)
    return keys


def _user_provider_keys(db: Session | None, user_id: str | None) -> dict[str, str]:
    return _decrypt_provider_keys(
        db, _user_llm_setting_key(user_id) if user_id else "", user_id, LLM_PROVIDERS
    )


def _user_stt_keys(db: Session | None, user_id: str | None) -> dict[str, str]:
    return _decrypt_provider_keys(
        db, _user_stt_setting_key(user_id) if user_id else "", user_id, STT_PROVIDERS
    )


def _provider_config(db: Session, user_id: str | None = None) -> dict[str, Any]:
    if user_id:
        user_setting = db.get(SystemSetting, _user_llm_setting_key(user_id))
        if user_setting and isinstance(user_setting.value, dict):
            uval = user_setting.value
            uprov = uval.get("provider")
            if isinstance(uprov, str) and uprov in LLM_PROVIDERS:
                return {
                    "provider": uprov,
                    "model": str(uval.get("model") or _default_model_for_provider(uprov)),
                    "enabled": bool(uval.get("enabled", True)),
                }
    setting = db.get(SystemSetting, "llm")
    if setting:
        return setting.value
    if not _credential_configured(LLM_PROVIDER):
        if GROQ_API_KEY:
            return {"provider": "groq", "model": GROQ_MODEL, "enabled": True}
        if GOOGLE_API_KEY:
            return {"provider": "google", "model": "gemini-2.5-flash", "enabled": True}
        if ANTHROPIC_API_KEY:
            return {"provider": "anthropic", "model": "claude-sonnet-4-5", "enabled": True}
    return {"provider": LLM_PROVIDER, "model": LLM_MODEL, "enabled": True}


def _credential_configured(provider: str) -> bool:
    return bool(
        {
            "openai": OPENAI_API_KEY,
            "anthropic": ANTHROPIC_API_KEY,
            "google": GOOGLE_API_KEY,
            "groq": GROQ_API_KEY,
        }.get(provider, "")
    )


def _user_has_credential(provider: str, db: Session | None, user_id: str | None) -> bool:
    if user_id and db is not None and provider in _user_provider_keys(db, user_id):
        return True
    return _credential_configured(provider)


def _user_llm_providers_view(db: Session, user_id: str) -> list[dict[str, Any]]:
    selected = _provider_config(db, user_id=user_id)
    user_keys = _user_provider_keys(db, user_id)
    items: list[dict[str, Any]] = []
    for provider in LLM_PROVIDERS:
        user_key = user_keys.get(provider, "")
        server_configured = _credential_configured(provider)
        user_configured = bool(user_key)
        is_selected = provider == selected.get("provider")
        items.append(
            {
                "provider": provider,
                "selected": is_selected,
                "enabled": is_selected and bool(selected.get("enabled", True)),
                "configured": user_configured or server_configured,
                "user_key_configured": user_configured,
                "server_key_configured": server_configured,
                "key_hint": mask_api_key(user_key) if user_configured else None,
                "default_model": _default_model_for_provider(provider),
                "selected_model": selected.get("model") if is_selected else None,
            }
        )
    return items


def _stt_server_credential_configured(provider: str) -> bool:
    return bool(
        {
            "deepgram": DEEPGRAM_API_KEY,
            "groq": GROQ_API_KEY,
            "openai": OPENAI_API_KEY,
        }.get(provider, "")
    )


def _user_stt_has_credential(provider: str, db: Session | None, user_id: str | None) -> bool:
    if user_id and db is not None and provider in _user_stt_keys(db, user_id):
        return True
    return _stt_server_credential_configured(provider)


def _stt_config(
    db: Session,
    user_id: str | None = None,
    default_provider: str | None = None,
) -> dict[str, Any]:
    if user_id:
        user_setting = db.get(SystemSetting, _user_stt_setting_key(user_id))
        if user_setting and isinstance(user_setting.value, dict):
            uval = user_setting.value
            uprov = uval.get("provider")
            if isinstance(uprov, str) and uprov in STT_PROVIDERS:
                return {
                    "provider": uprov,
                    "model": str(uval.get("model") or _default_stt_model_for_provider(uprov)),
                    "explicit": True,
                }
    fallback = default_provider or resolved_asr_provider()
    return {
        "provider": fallback,
        "model": _default_stt_model_for_provider(fallback) if fallback in STT_PROVIDERS else None,
        "explicit": False,
    }


def _user_stt_providers_view(db: Session, user_id: str) -> list[dict[str, Any]]:
    selected = _stt_config(db, user_id=user_id)
    user_keys = _user_stt_keys(db, user_id)
    items: list[dict[str, Any]] = []
    for provider in STT_PROVIDERS:
        user_key = user_keys.get(provider, "")
        server_configured = _stt_server_credential_configured(provider)
        user_configured = bool(user_key)
        is_selected = provider == selected.get("provider")
        items.append(
            {
                "provider": provider,
                "selected": is_selected,
                "configured": user_configured or server_configured,
                "user_key_configured": user_configured,
                "server_key_configured": server_configured,
                "key_hint": mask_api_key(user_key) if user_configured else None,
                "default_model": _default_stt_model_for_provider(provider),
                "selected_model": selected.get("model") if is_selected else None,
            }
        )
    return items


def _owned_recording(db: Session, recording_id: str, user_id: str) -> Recording:
    recording = db.scalar(select(Recording).where(Recording.id == recording_id, Recording.user_id == user_id))
    if recording is None:
        raise _http_error("RESOURCE_NOT_FOUND", "The requested recording was not found.", 404)
    return recording


def _owned_memory(db: Session, memory_id: str, user_id: str) -> Memory:
    memory = db.scalar(
        select(Memory).where(Memory.id == memory_id, Memory.user_id == user_id, Memory.is_deleted.is_(False))
    )
    if memory is None:
        raise _http_error("RESOURCE_NOT_FOUND", "The requested memory was not found.", 404)
    return memory


def _owned_conversation(db: Session, conversation_id: str, user_id: str) -> Conversation:
    conversation = db.scalar(
        select(Conversation).where(Conversation.id == conversation_id, Conversation.user_id == user_id)
    )
    if conversation is None:
        raise _http_error("RESOURCE_NOT_FOUND", "The requested conversation was not found.", 404)
    return conversation


def _new_job(db: Session, user_id: str, job_type: str, request_data: dict[str, Any]) -> Job:
    job = Job(user_id=user_id, job_type=job_type, status="queued", request_data=request_data)
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def _complete_job(db: Session, job: Job, result: dict[str, Any]) -> None:
    job.status = "completed"
    job.progress = 1.0
    job.result = result
    job.completed_at = utc_now()
    db.commit()


def _fail_job(db: Session, job: Job, code: str, message: str) -> None:
    job.status = "failed"
    job.error_code = code
    job.error_message = message
    job.completed_at = utc_now()
    db.commit()


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    dot = sum(a * b for a, b in zip(left, right, strict=True))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if left_norm == 0 or right_norm == 0:
        return 0.0
    return dot / (left_norm * right_norm)


_SEARCH_STOPWORDS = frozenset(
    {
        "a", "about", "an", "and", "are", "as", "at", "be", "by", "can", "could", "create",
        "did", "do", "does", "for", "from", "give", "had", "has", "have", "how", "i", "in",
        "is", "it", "last", "me", "my", "of", "on", "one", "or", "our", "please", "should",
        "tell", "that", "the", "their", "them", "these", "this", "those", "to", "want",
        "wanted", "was", "we", "were", "what", "when", "where", "which", "who", "why",
        "will", "with", "would", "you", "your",
    }
)
_TOKEN_PATTERN = re.compile(r"[^\s.,!?;:\"'()\[\]{}/\\|<>`~@#$%^&*+=]+")


def _tokenize_text(text_value: str) -> list[str]:
    return _TOKEN_PATTERN.findall(text_value.lower())


def _extract_search_terms(query: str) -> list[str]:
    raw_tokens = _tokenize_text(query)
    filtered = [token for token in raw_tokens if len(token) >= 2 and token not in _SEARCH_STOPWORDS]
    if not filtered:
        filtered = [token for token in raw_tokens if len(token) >= 2] or raw_tokens
    return list(dict.fromkeys(filtered))


def _field_token_hits(text_value: str, terms: list[str]) -> float:
    if not text_value or not terms:
        return 0.0
    tokens = _tokenize_text(text_value)
    if not tokens:
        return 0.0
    token_set = set(tokens)
    hits = 0.0
    for term in terms:
        if term in token_set:
            hits += 1.0
        elif len(term) >= 4 and any(tok.startswith(term) or term.startswith(tok) for tok in token_set if len(tok) >= 4):
            hits += 0.6
    return hits


def _lexical_memory_score(memory: Memory, query_lower: str, terms: list[str]) -> float:
    if not terms and not query_lower:
        return 0.0
    title_text = memory.title or ""
    content_text = memory.content or ""
    summary_text = memory.summary or ""
    topics_text = " ".join(memory.topics or [])
    entities_text = " ".join(memory.entities or [])
    decisions_text = " ".join(memory.decisions or [])
    action_text = " ".join(memory.action_items or [])

    score = (
        2.5 * _field_token_hits(title_text, terms)
        + 2.0 * _field_token_hits(entities_text, terms)
        + 2.0 * _field_token_hits(topics_text, terms)
        + 1.8 * _field_token_hits(decisions_text, terms)
        + 1.8 * _field_token_hits(action_text, terms)
        + 1.2 * _field_token_hits(content_text, terms)
        + 0.6 * _field_token_hits(summary_text, terms)
    )
    if len(query_lower) >= 4:
        combined_lower = f"{title_text} {content_text} {entities_text} {decisions_text} {action_text}".lower()
        if query_lower in combined_lower:
            score += 2.0
    return score


def _search_candidates(
    db: Session,
    user: User,
    query: str,
    top_k: int,
    memory_type: str | None = None,
    recording_id: str | None = None,
    transcript_id: str | None = None,
    from_date: datetime | None = None,
    to_date: datetime | None = None,
) -> tuple[list[tuple[Memory, float]], str]:
    filters = [Memory.user_id == user.id, Memory.is_deleted.is_(False)]
    if memory_type:
        filters.append(Memory.memory_type == memory_type)
    if recording_id:
        filters.append(Memory.recording_id == recording_id)
    if transcript_id:
        filters.append(Memory.transcript_id == transcript_id)
    filters.extend(_date_range_filters(from_date, to_date, Memory.created_at))
    available = list(db.scalars(select(Memory).where(*filters).order_by(Memory.created_at.desc())).all())
    embedding_failed = False
    vector = None
    emb_provider = active_embedding_provider(OPENAI_API_KEY)
    emb_model = active_embedding_model_name(OPENAI_API_KEY)
    if is_local_embedding_provider(emb_provider) or (user.external_processing_consent and (OPENAI_API_KEY or emb_provider != "unconfigured")):
        try:
            vector = embed_text(query)
        except ProviderFailure as error:
            embedding_failed = True
            logger.warning("Query embedding failed; using keyword retrieval: %s", error.code)
        except (httpx.TimeoutException, httpx.RequestError):
            embedding_failed = True
            logger.warning("Query embedding provider request failed; using keyword retrieval.")

    semantic_scores: dict[str, float] = {}
    if vector:
        if engine.dialect.name == "postgresql":
            vector_literal = "[" + ",".join(str(value) for value in vector) + "]"
            conditions = [
                "user_id = :user_id",
                "is_deleted = false",
                "embedding IS NOT NULL",
                "(embedding_model = :embedding_model OR embedding_model IS NULL)",
            ]
            parameters: dict[str, Any] = {
                "user_id": user.id,
                "vector": vector_literal,
                "embedding_model": emb_model,
                "limit": max(top_k * 4, 20),
            }
            if memory_type:
                conditions.append("memory_type = :memory_type")
                parameters["memory_type"] = memory_type
            if recording_id:
                conditions.append("recording_id = :recording_id")
                parameters["recording_id"] = recording_id
            if transcript_id:
                conditions.append("transcript_id = :transcript_id")
                parameters["transcript_id"] = transcript_id
            if from_date:
                conditions.append("created_at >= :from_date")
                parameters["from_date"] = from_date
            if to_date:
                conditions.append("created_at <= :to_date")
                parameters["to_date"] = to_date
            ids = db.execute(
                text(
                    "SELECT id FROM memories WHERE "
                    + " AND ".join(conditions)
                    + " ORDER BY embedding <=> CAST(:vector AS vector) LIMIT :limit"
                ),
                parameters,
            ).scalars().all()
            lookup = {memory.id: memory for memory in available}
            ordered = [lookup[memory_id] for memory_id in ids if memory_id in lookup]
            for memory in ordered:
                if memory.embedding and len(memory.embedding) == len(vector):
                    score = _cosine_similarity(vector, memory.embedding)
                    if score > 0:
                        semantic_scores[memory.id] = score
        else:
            for memory in available:
                if memory.embedding and len(memory.embedding) == len(vector):
                    if memory.embedding_model and memory.embedding_model != emb_model:
                        continue
                    score = _cosine_similarity(vector, memory.embedding)
                    if score > 0:
                        semantic_scores[memory.id] = score

    terms = _extract_search_terms(query)
    query_lower = query.strip().lower()
    lexical_scores: dict[str, float] = {}
    safe_ts_terms = [term for term in terms if term.isalnum()]
    if engine.dialect.name == "postgresql" and safe_ts_terms:
        or_tsquery = " | ".join(safe_ts_terms)
        ts_conditions = [
            "user_id = :user_id",
            "is_deleted = false",
            "to_tsvector('simple', coalesce(title,'') || ' ' || coalesce(summary,'') || ' ' || coalesce(content,'')) @@ to_tsquery('simple', :ts_query)",
        ]
        ts_params: dict[str, Any] = {"user_id": user.id, "ts_query": or_tsquery}
        if memory_type:
            ts_conditions.append("memory_type = :memory_type")
            ts_params["memory_type"] = memory_type
        if recording_id:
            ts_conditions.append("recording_id = :recording_id")
            ts_params["recording_id"] = recording_id
        if transcript_id:
            ts_conditions.append("transcript_id = :transcript_id")
            ts_params["transcript_id"] = transcript_id
        if from_date:
            ts_conditions.append("created_at >= :from_date")
            ts_params["from_date"] = from_date
        if to_date:
            ts_conditions.append("created_at <= :to_date")
            ts_params["to_date"] = to_date
        ts_rows = db.execute(
            text(
                "SELECT id, ts_rank_cd(to_tsvector('simple', coalesce(title,'') || ' ' || coalesce(summary,'') || ' ' || coalesce(content,'')), to_tsquery('simple', :ts_query)) AS rank "
                "FROM memories WHERE "
                + " AND ".join(ts_conditions)
            ),
            ts_params,
        ).all()
        for row_id, rank in ts_rows:
            if rank and float(rank) > 0:
                lexical_scores[row_id] = float(rank) * 5.0

    for memory in available:
        score = _lexical_memory_score(memory, query_lower, terms)
        if score > 0:
            lexical_scores[memory.id] = max(lexical_scores.get(memory.id, 0.0), score)

    if semantic_scores and lexical_scores:
        max_lexical = max(lexical_scores.values())
        candidate_ids = set(semantic_scores) | set(lexical_scores)
        combined_scores = {
            memory_id: 0.7 * semantic_scores.get(memory_id, 0.0)
            + 0.3 * lexical_scores.get(memory_id, 0.0) / max_lexical
            for memory_id in candidate_ids
        }
        mode = "hybrid"
    elif semantic_scores:
        combined_scores = semantic_scores
        mode = "semantic"
    else:
        combined_scores = lexical_scores
        mode = "keyword_fallback" if embedding_failed else "keyword"
    lookup = {memory.id: memory for memory in available}
    ranked = sorted(
        ((lookup[memory_id], score) for memory_id, score in combined_scores.items()),
        key=lambda result: result[1],
        reverse=True,
    )
    config = _provider_config(db, user_id=user.id)
    has_llm = bool(
        user.external_processing_consent
        and config.get("enabled", True)
        and _user_has_credential(config["provider"], db, user.id)
    )
    if ranked and has_llm:
        with use_provider_api_keys(_user_provider_keys(db, user.id)):
            reranked, did_rerank = rerank_candidates(
                query,
                ranked[: max(top_k * 3, 12)],
                top_k,
                provider=config["provider"],
                model=config["model"],
                has_llm_credential=has_llm,
            )
        if did_rerank:
            return reranked, f"{mode}_reranked"
    return ranked[:top_k], mode


def _admin_user(user: User = Depends(current_user)) -> User:
    if user.role != "admin":
        raise _http_error("ACCESS_DENIED", "Administrator access is required.", 403)
    return user


from . import admin, agents, auth, conversations, exports, health, jobs, memories, recordings, sources, transcripts

for endpoint_router in (
    health.router,
    auth.router,
    agents.router,
    recordings.router,
    sources.router,
    transcripts.router,
    memories.router,
    conversations.router,
    jobs.router,
    exports.router,
    admin.router,
):
    app.include_router(endpoint_router, prefix="/api/v1")

