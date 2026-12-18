import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, File, Form, Header, UploadFile
from sqlalchemy.orm import Session

from ....core.config import MAX_NOTE_BYTES, OPENAI_API_KEY
from ....core.security import current_user
from ....infrastructure.database.models import Memory, Recording, Transcript, User
from ....infrastructure.database.session import get_db
from ....modules.embeddings.service import (
    active_embedding_model_name,
    active_embedding_provider,
    build_memory_embedding_text,
    embed_text,
    is_local_embedding_provider,
)
from ....workers.queue import enqueue_job
from ..schemas import NoteIngestRequest
from .routes import (
    _begin_idempotency,
    _finish_idempotency,
    _http_error,
    _new_job,
    _record_audit_event,
    _release_idempotency,
    _require_external_consent,
    success,
    utc_now,
)

ALLOWED_TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".csv", ".json"}
ALLOWED_TEMPLATES = {"executive", "one_on_one", "sales", "standup", "lecture"}


def _split_text_to_segments(content: str) -> list[dict[str, Any]]:
    paragraphs = [part.strip() for part in content.replace("\r\n", "\n").split("\n\n") if part.strip()]
    if not paragraphs:
        paragraphs = [content.strip()]
    segments: list[dict[str, Any]] = []
    for paragraph in paragraphs:
        if len(paragraph) <= 800:
            segments.append(
                {
                    "segment_id": str(len(segments)),
                    "text": paragraph,
                    "start_time": 0.0,
                    "end_time": 0.0,
                }
            )
            continue
        lines = [line.strip() for line in paragraph.splitlines() if line.strip()]
        buffer = ""
        for line in lines:
            candidate = f"{buffer}\n{line}".strip() if buffer else line
            if len(candidate) > 800 and buffer:
                segments.append(
                    {
                        "segment_id": str(len(segments)),
                        "text": buffer,
                        "start_time": 0.0,
                        "end_time": 0.0,
                    }
                )
                buffer = line
            else:
                buffer = candidate
        if buffer:
            segments.append(
                {
                    "segment_id": str(len(segments)),
                    "text": buffer,
                    "start_time": 0.0,
                    "end_time": 0.0,
                }
            )
    return segments


def _ingest_text_source(
    db: Session,
    user: User,
    title: str,
    content: str,
    source_type: str,
    template: str,
    extract_memories_flag: bool,
    started_at: datetime | None,
) -> tuple[dict[str, Any], int]:
    if extract_memories_flag:
        _require_external_consent(user)

    cleaned_title = title.strip()[:250]
    cleaned_content = content.strip()
    segments = _split_text_to_segments(cleaned_content)
    recording = Recording(
        user_id=user.id,
        title=cleaned_title,
        source_type=source_type,
        status="queued" if extract_memories_flag else "completed",
        started_at=started_at.astimezone(timezone.utc) if started_at else utc_now(),
        audio_metadata={"template": template, "char_count": len(cleaned_content)},
    )
    db.add(recording)
    db.flush()
    transcript = Transcript(
        user_id=user.id,
        recording_id=recording.id,
        language="en",
        full_text=cleaned_content,
        segments=segments,
        processing_status="completed",
    )
    db.add(transcript)
    db.flush()

    if extract_memories_flag:
        job = _new_job(
            db,
            user.id,
            "audio_processing",
            {"recording_id": recording.id, "template": template},
        )
        enqueue_job(db, job, "app.workers.tasks.process_audio")
        _record_audit_event(
            db,
            user.id,
            "source.ingested",
            "recording",
            recording.id,
            {"source_type": source_type, "extract_memories": True},
        )
        return (
            {
                "recording_id": recording.id,
                "transcript_id": transcript.id,
                "job_id": job.id,
                "source_type": source_type,
                "status": "queued",
            },
            202,
        )

    memory = Memory(
        user_id=user.id,
        recording_id=recording.id,
        transcript_id=transcript.id,
        memory_type="semantic",
        title=cleaned_title,
        content=cleaned_content,
        summary=cleaned_content[:240],
        topics=[source_type],
        source_segment_ids=[seg["segment_id"] for seg in segments[:20]],
    )
    emb_provider = active_embedding_provider(OPENAI_API_KEY)
    if is_local_embedding_provider(emb_provider) or (
        user.external_processing_consent and (OPENAI_API_KEY or emb_provider != "unconfigured")
    ):
        try:
            memory.embedding = embed_text(
                build_memory_embedding_text(memory.title, memory.content, topics=memory.topics)
            )
            if memory.embedding:
                memory.embedding_model = active_embedding_model_name(OPENAI_API_KEY)
                memory.embedding_status = "indexed"
        except Exception:
            memory.embedding_status = "failed"
    db.add(memory)
    db.commit()
    db.refresh(memory)
    _record_audit_event(
        db,
        user.id,
        "source.ingested",
        "recording",
        recording.id,
        {"source_type": source_type, "extract_memories": False},
    )
    return (
        {
            "recording_id": recording.id,
            "transcript_id": transcript.id,
            "memory_ids": [memory.id],
            "source_type": source_type,
            "status": "completed",
        },
        201,
    )


def ingest_note(
    payload: NoteIngestRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    request_sig = {
        "title": payload.title.strip(),
        "source_type": payload.source_type,
        "template": payload.template,
        "extract_memories": payload.extract_memories,
        "content_len": len(payload.content),
    }
    idempotency_record, replay = _begin_idempotency(
        db, user.id, "source.ingest", idempotency_key, request_sig
    )
    if replay is not None:
        return replay
    completed = False
    try:
        data, status_code = _ingest_text_source(
            db,
            user,
            payload.title,
            payload.content,
            payload.source_type,
            payload.template,
            payload.extract_memories,
            payload.started_at,
        )
        _finish_idempotency(db, idempotency_record, data, status_code)
        completed = True
        return success(data, code=status_code)
    finally:
        if not completed:
            _release_idempotency(db, idempotency_record)


async def upload_document_source(
    file: UploadFile = File(...),
    title: str | None = Form(default=None),
    template: str = Form(default="executive"),
    extract_memories: bool = Form(default=True),
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    filename = file.filename or "document.txt"
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_TEXT_EXTENSIONS:
        raise _http_error(
            "INVALID_DOCUMENT_FORMAT",
            "Only .txt, .md, .markdown, .csv, and .json documents are supported.",
            415,
        )
    if template not in ALLOWED_TEMPLATES:
        raise _http_error("REQUEST_VALIDATION_FAILED", "Unsupported extraction template.", 422)
    try:
        raw_bytes = await file.read(MAX_NOTE_BYTES + 1)
    finally:
        await file.close()
    if not raw_bytes:
        raise _http_error("INVALID_DOCUMENT_FORMAT", "The uploaded document is empty.", 422)
    if len(raw_bytes) > MAX_NOTE_BYTES:
        raise _http_error("PAYLOAD_TOO_LARGE", "The document exceeds the 2 MB limit.", 413)
    try:
        text_content = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as error:
        raise _http_error("INVALID_DOCUMENT_FORMAT", "Documents must be UTF-8 encoded text.", 422) from error
    if suffix == ".json":
        try:
            text_content = json.dumps(json.loads(text_content), ensure_ascii=False, indent=2)
        except json.JSONDecodeError as error:
            raise _http_error("INVALID_DOCUMENT_FORMAT", "The uploaded .json file is not valid JSON.", 422) from error
    if not text_content.strip():
        raise _http_error("INVALID_DOCUMENT_FORMAT", "The uploaded document contains no text.", 422)

    resolved_title = (title or Path(filename).stem or "Imported Document").strip()
    data, status_code = _ingest_text_source(
        db,
        user,
        resolved_title,
        text_content,
        "document",
        template,
        extract_memories,
        None,
    )
    return success(data, code=status_code)


router = APIRouter()
router.add_api_route("/sources/ingest", ingest_note, methods=["POST"])
router.add_api_route("/sources/upload", upload_document_source, methods=["POST"])
