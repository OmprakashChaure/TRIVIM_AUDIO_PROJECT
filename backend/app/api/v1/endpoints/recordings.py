import asyncio
import json
import subprocess
import wave
from datetime import datetime, timezone
from urllib.parse import urlencode

import imageio_ffmpeg
import websockets
from fastapi import APIRouter, WebSocket, WebSocketDisconnect
from fastapi.responses import Response
from sqlalchemy import or_

from ....core.storage import read_decrypted_file, storage_encryption_active, write_encrypted_file
from ....modules.llm_providers.base import ProviderFailure, pop_last_token_usage, use_provider_api_keys
from ....modules.memory.service import build_deterministic_mom, generate_meeting_mom
from ....modules.usage.service import record_usage_event

from .routes import (
    DEEPGRAM_API_KEY,
    DEEPGRAM_LANGUAGE,
    DEEPGRAM_MODEL,
    DEEPGRAM_SMART_FORMAT,
    Depends,
    Form,
    File,
    FileResponse,
    Header,
    HTTPException,
    Job,
    MAX_AUDIO_BYTES,
    Memory,
    OPENAI_API_KEY,
    OPENAI_TRANSCRIPTION_MODEL,
    Path,
    ProcessRequest,
    Recording,
    RecordingCreate,
    RecordingUpdateRequest,
    SUPPORTED_AUDIO_TYPES,
    Session,
    SessionLocal,
    TokenSession,
    Transcript,
    UPLOAD_DIR,
    UploadFile,
    User,
    _credential_configured,
    _http_error,
    _begin_idempotency,
    _date_range_filters,
    _finish_idempotency,
    _new_job,
    _owned_recording,
    _pagination_offset,
    _pagination_result,
    _provider_config,
    _record_audit_event,
    _recording_view,
    _release_idempotency,
    _require_external_consent,
    _stt_config,
    _user_has_credential,
    _user_provider_keys,
    _user_stt_has_credential,
    _user_stt_keys,
    current_user,
    decode_access_token,
    enqueue_job,
    get_db,
    iso,
    logger,
    resolved_asr_provider,
    select,
    success,
    utc_now,
)


def _detect_audio_signature(header: bytes) -> str | None:
    if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
        return "audio/wav"
    if header.startswith(b"fLaC"):
        return "audio/flac"
    if len(header) >= 8 and header[4:8] == b"ftyp":
        return "audio/mp4"
    if header.startswith(b"OggS"):
        return "audio/ogg"
    if header.startswith(b"\x1a\x45\xdf\xa3"):
        return "audio/webm"
    if header.startswith(b"ID3"):
        return "audio/mpeg"
    if len(header) >= 2 and header[0] == 0xFF and (header[1] & 0xF6) == 0xF0:
        return "audio/aac"
    # MP3 streams can begin with zero padding or frame sync within the first 4 KB
    for idx in range(max(0, len(header) - 1)):
        if header[idx] == 0xFF and (header[idx + 1] & 0xE0) == 0xE0:
            return "audio/mpeg"
    return None


def _ffmpeg_probe_audio(path) -> bool:
    try:
        result = subprocess.run(
            [
                imageio_ffmpeg.get_ffmpeg_exe(),
                "-nostdin",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                str(path),
                "-map",
                "0:a:0",
                "-t",
                "0.1",
                "-f",
                "null",
                "-",
            ],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
            check=False,
        )
        return result.returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _validate_audio_file(path, content_type: str) -> dict[str, int | float | str]:
    with path.open("rb") as audio_file:
        header = audio_file.read(4096)
    detected = _detect_audio_signature(header)
    if content_type in {"audio/wav", "audio/x-wav", "audio/wave", "audio/vnd.wave"}:
        valid_header = detected == "audio/wav" or (detected is not None and _ffmpeg_probe_audio(path))
    elif content_type == "audio/flac":
        valid_header = detected == "audio/flac" or _ffmpeg_probe_audio(path)
    elif content_type in {"audio/mp4", "audio/x-m4a", "audio/m4a", "video/mp4"}:
        valid_header = detected == "audio/mp4" or _ffmpeg_probe_audio(path)
    elif content_type in {"audio/mpeg", "audio/mp3"}:
        valid_header = detected == "audio/mpeg" or _ffmpeg_probe_audio(path)
    elif content_type in {"audio/ogg", "audio/opus"}:
        valid_header = detected == "audio/ogg" or _ffmpeg_probe_audio(path)
    elif content_type in {"audio/webm", "video/webm"}:
        valid_header = detected == "audio/webm" or _ffmpeg_probe_audio(path)
    elif content_type == "audio/aac":
        valid_header = detected in {"audio/aac", "audio/mp4"} or _ffmpeg_probe_audio(path)
    elif content_type in {"", "application/octet-stream"}:
        valid_header = detected is not None or _ffmpeg_probe_audio(path)
    else:
        valid_header = False
    if not valid_header:
        raise _http_error("INVALID_AUDIO_FORMAT", "The uploaded file header does not match a supported audio format.", 422)

    resolved_format = detected or content_type
    metadata: dict[str, int | float | str] = {"format": resolved_format}
    if resolved_format == "audio/wav":
        try:
            with wave.open(str(path), "rb") as audio_file:
                channels = audio_file.getnchannels()
                sample_width = audio_file.getsampwidth()
                sample_rate = audio_file.getframerate()
                frame_count = audio_file.getnframes()
        except (wave.Error, EOFError, OSError) as error:
            raise _http_error("INVALID_AUDIO_FORMAT", "The uploaded WAV file is corrupted or incomplete.", 422) from error
        if channels < 1 or sample_width not in {1, 2, 3, 4} or sample_rate < 1 or frame_count < 1:
            raise _http_error("INVALID_AUDIO_FORMAT", "The uploaded WAV file has invalid stream metadata.", 422)
        metadata.update(
            {
                "channels": channels,
                "sample_width_bytes": sample_width,
                "sample_rate_hz": sample_rate,
                "duration_seconds": frame_count / sample_rate,
            }
        )
    return metadata


def get_recording_capabilities(db: Session = Depends(get_db), user: User = Depends(current_user)):
    default_provider = resolved_asr_provider()
    stt_cfg = _stt_config(db, user_id=user.id, default_provider=default_provider)
    provider = str(stt_cfg.get("provider") or default_provider)
    asr_configured = (
        _user_stt_has_credential(provider, db, user.id)
        if stt_cfg.get("explicit")
        else bool(DEEPGRAM_API_KEY or OPENAI_API_KEY or _user_stt_has_credential(provider, db, user.id))
    )
    using_deepgram = provider == "deepgram"
    return success(
        {
            "asr_provider": provider,
            "asr_configured": asr_configured,
            "asr_model": stt_cfg.get("model") if provider != "unconfigured" else None,
            "language_mode": DEEPGRAM_LANGUAGE if using_deepgram else "auto",
            "smart_format": DEEPGRAM_SMART_FORMAT if using_deepgram else False,
            "diarization_supported": provider != "groq",
            "llm_configured": any(_user_has_credential(name, db, user.id) for name in ("groq", "openai", "anthropic", "google")),
        }
    )


def create_recording(payload: RecordingCreate, db: Session = Depends(get_db), user: User = Depends(current_user)):
    started_at = payload.started_at.astimezone(timezone.utc) if payload.started_at else utc_now()
    recording = Recording(
        user_id=user.id,
        title=payload.title.strip(),
        source_type=payload.source_type,
        status="created",
        started_at=started_at,
    )
    db.add(recording)
    db.commit()
    db.refresh(recording)
    return success(_recording_view(recording), code=201)

def list_recordings(
    page_size: int = 20,
    page_token: str | None = None,
    status: str | None = None,
    status_filter: str | None = None,
    q: str | None = None,
    from_date: datetime | None = None,
    to_date: datetime | None = None,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    offset = _pagination_offset(page_size, page_token)
    query = select(Recording).where(Recording.user_id == user.id)
    selected_status = status or status_filter
    if selected_status:
        query = query.where(Recording.status == selected_status)
    if q and q.strip():
        pattern = f"%{q.strip()}%"
        query = query.outerjoin(Transcript, Transcript.recording_id == Recording.id).where(
            or_(Recording.title.ilike(pattern), Transcript.full_text.ilike(pattern))
        )
    query = query.where(*_date_range_filters(from_date, to_date, Recording.created_at))
    items = list(db.scalars(query.order_by(Recording.created_at.desc()).offset(offset).limit(page_size + 1)).all())
    data = [_recording_view(item) for item in items]
    return success(_pagination_result(data, page_size, offset))

def get_recording(recording_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    return success(_recording_view(_owned_recording(db, recording_id, user.id)))


def delete_recording(recording_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    recording = _owned_recording(db, recording_id, user.id)
    audio_path = Path(recording.audio_path) if recording.audio_path else None
    db.query(Memory).filter(Memory.recording_id == recording.id, Memory.user_id == user.id).delete(synchronize_session=False)
    db.query(Transcript).filter(Transcript.recording_id == recording.id, Transcript.user_id == user.id).delete(synchronize_session=False)
    db.delete(recording)
    db.flush()
    if audio_path:
        try:
            resolved = audio_path.resolve()
            if resolved.is_relative_to(UPLOAD_DIR.resolve()) and resolved.is_file():
                resolved.unlink()
        except OSError:
            logger.warning("Could not delete audio file for recording %s.", recording_id)
    _record_audit_event(db, user.id, "recording.deleted", "recording", recording_id)
    db.commit()
    return success({"deleted": True, "recording_id": recording_id})

async def upload_audio(
    recording_id: str,
    file: UploadFile = File(...),
    metadata: str | None = Form(default=None),
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    recording = _owned_recording(db, recording_id, user.id)
    audio_metadata = {}
    if metadata is not None:
        if len(metadata) > 16_384:
            raise _http_error("INVALID_AUDIO_METADATA", "Audio metadata exceeds the maximum permitted size.", 422)
        try:
            parsed_metadata = json.loads(metadata)
        except json.JSONDecodeError as error:
            raise _http_error("INVALID_AUDIO_METADATA", "Audio metadata must be valid JSON.", 422) from error
        if not isinstance(parsed_metadata, dict):
            raise _http_error("INVALID_AUDIO_METADATA", "Audio metadata must be a JSON object.", 422)
        audio_metadata = parsed_metadata
    content_type = (file.content_type or "").lower().split(";", maxsplit=1)[0].strip()
    suffix = Path(file.filename or "audio").suffix.lower()
    allowed_extensions = {".aac", ".flac", ".m4a", ".mp3", ".mp4", ".oga", ".ogg", ".opus", ".wav", ".webm"}
    if suffix and suffix not in allowed_extensions:
        raise _http_error("INVALID_AUDIO_FORMAT", "The uploaded file extension is not supported.", 415)
    if content_type in {"", "application/octet-stream"} and suffix not in allowed_extensions:
        raise _http_error("INVALID_AUDIO_FORMAT", "The uploaded file type is not supported.", 415)
    if content_type not in SUPPORTED_AUDIO_TYPES and not (
        content_type in {"", "application/octet-stream"} and suffix in allowed_extensions
    ):
        raise _http_error("INVALID_AUDIO_FORMAT", "The uploaded file type is not supported.", 415)
    target = UPLOAD_DIR / f"{recording.id}{suffix or '.audio'}"
    temporary = target.with_suffix(target.suffix + ".upload")
    size = 0
    try:
        with temporary.open("wb") as output:
            while chunk := await file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_AUDIO_BYTES:
                    raise _http_error("PAYLOAD_TOO_LARGE", "The audio upload exceeds the configured size limit.", 413)
                output.write(chunk)
        if size == 0:
            raise _http_error("INVALID_AUDIO_FORMAT", "The uploaded audio file is empty.", 422)
        detected_metadata = _validate_audio_file(temporary, content_type)
        if storage_encryption_active():
            write_encrypted_file(target, temporary.read_bytes())
            temporary.unlink(missing_ok=True)
        else:
            temporary.replace(target)
    except HTTPException:
        temporary.unlink(missing_ok=True)
        raise
    except OSError as error:
        temporary.unlink(missing_ok=True)
        logger.exception("Audio upload could not be saved.")
        raise _http_error("AUDIO_UPLOAD_FAILED", "The server could not save the uploaded audio.", 500) from error
    finally:
        await file.close()
    old_audio = Path(recording.audio_path) if recording.audio_path else None
    recording.audio_path = str(target)
    recording.audio_uploaded_at = utc_now()
    recording.file_size = size
    recording.content_type = str(detected_metadata.get("format") or content_type)
    recording.audio_metadata = {**audio_metadata, **detected_metadata}
    if "duration_seconds" in detected_metadata:
        recording.duration_seconds = float(detected_metadata["duration_seconds"])
    elif isinstance(audio_metadata.get("duration_seconds"), (int, float)) and float(audio_metadata["duration_seconds"]) > 0:
        recording.duration_seconds = float(audio_metadata["duration_seconds"])
    recording.status = "uploaded"
    db.commit()
    if old_audio and old_audio != target and old_audio.is_file():
        old_audio.unlink()
    return success(
        {
            "recording_id": recording.id,
            "status": recording.status,
            "file_size": size,
            "uploaded_at": iso(utc_now()),
        }
    )

def download_audio(recording_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    recording = _owned_recording(db, recording_id, user.id)
    if not recording.audio_path or not Path(recording.audio_path).is_file():
        raise _http_error("RESOURCE_NOT_FOUND", "The recording audio was not found.", 404)
    audio_path = Path(recording.audio_path)
    media_type = recording.content_type or "application/octet-stream"
    if storage_encryption_active():
        try:
            return Response(content=read_decrypted_file(audio_path), media_type=media_type)
        except Exception as error:
            raise _http_error("AUDIO_DECRYPTION_FAILED", "Could not decrypt stored audio.", 500) from error
    return FileResponse(recording.audio_path, media_type=media_type)

def update_recording_metadata(
    recording_id: str,
    payload: RecordingUpdateRequest,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    recording = _owned_recording(db, recording_id, user.id)
    metadata = dict(recording.audio_metadata or {})
    if payload.title is not None:
        recording.title = payload.title.strip()
    if payload.speaker_names is not None:
        cleaned_speakers = {
            str(key)[:40]: str(value).strip()[:80]
            for key, value in payload.speaker_names.items()
            if str(key).strip() and str(value).strip()
        }
        metadata["speaker_names"] = cleaned_speakers
    if payload.notes is not None:
        metadata["notes"] = payload.notes
    if payload.template is not None:
        metadata["template"] = payload.template
    if payload.action_items_done is not None:
        metadata["action_items_done"] = {
            str(key)[:160]: bool(val) for key, val in payload.action_items_done.items()
        }
    recording.audio_metadata = metadata
    db.commit()
    db.refresh(recording)
    return success(_recording_view(recording))


def generate_recording_mom(
    recording_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    recording = _owned_recording(db, recording_id, user.id)
    transcript = recording.transcript
    if transcript is None or not (transcript.full_text or "").strip():
        raise _http_error("INVALID_RECORDING_STATE", "Transcribe this recording before generating MoM.", 409)
    metadata = dict(recording.audio_metadata or {})
    raw_speakers = metadata.get("speaker_names")
    speaker_names = raw_speakers if isinstance(raw_speakers, dict) and raw_speakers else None
    rec_date = recording.started_at or recording.created_at
    date_label = rec_date.strftime("%A, %b %d, %Y %I:%M %p") if rec_date else ""
    linked_memories = [
        {
            "title": m.title,
            "summary": m.summary,
            "content": m.content,
            "decisions": m.decisions or [],
            "action_items": m.action_items or [],
        }
        for m in db.scalars(
            select(Memory).where(
                Memory.recording_id == recording.id,
                Memory.user_id == user.id,
                Memory.is_deleted.is_(False),
            )
        ).all()
    ]
    config = _provider_config(db, user_id=user.id)
    use_ai = bool(
        user.external_processing_consent
        and config.get("enabled", True)
        and _user_has_credential(config["provider"], db, user.id)
    )
    if use_ai:
        try:
            with use_provider_api_keys(_user_provider_keys(db, user.id)):
                mom = generate_meeting_mom(
                    recording.title,
                    date_label,
                    transcript.full_text,
                    provider=config["provider"],
                    model=config["model"],
                    source_segments=transcript.segments,
                    speaker_names=speaker_names,
                    memories=linked_memories,
                )
            llm_usage = pop_last_token_usage()
            record_usage_event(
                db,
                user.id,
                "mom_generation",
                config["provider"],
                config["model"],
                float((llm_usage or {}).get("input_tokens") or max(len(transcript.full_text) // 4, 1)),
                float((llm_usage or {}).get("output_tokens") or 400),
                unit_type="tokens",
            )
        except ProviderFailure:
            mom = build_deterministic_mom(
                recording.title,
                date_label,
                transcript.full_text,
                source_segments=transcript.segments,
                speaker_names=speaker_names,
                memories=linked_memories,
            )
    else:
        mom = build_deterministic_mom(
            recording.title,
            date_label,
            transcript.full_text,
            source_segments=transcript.segments,
            speaker_names=speaker_names,
            memories=linked_memories,
        )
    metadata["mom"] = mom
    recording.audio_metadata = metadata
    db.commit()
    db.refresh(recording)
    return success(_recording_view(recording))


def process_recording(
    recording_id: str,
    _payload: ProcessRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    _require_external_consent(user)
    recording = _owned_recording(db, recording_id, user.id)
    cleaned_keyterms = [term.strip()[:80] for term in _payload.keyterms if term.strip()][:30]
    request_data: dict[str, object] = {
        "recording_id": recording_id,
        "enable_diarization": _payload.enable_diarization,
    }
    if _payload.language and _payload.language.strip():
        request_data["language"] = _payload.language.strip()
    if cleaned_keyterms:
        request_data["keyterms"] = cleaned_keyterms
    if _payload.template and _payload.template != "executive":
        request_data["template"] = _payload.template
    idempotency_record, replay = _begin_idempotency(
        db, user.id, f"recording.process:{recording_id}", idempotency_key, request_data
    )
    if replay is not None:
        return replay
    completed = False
    try:
        if not recording.audio_path or not Path(recording.audio_path).is_file():
            raise _http_error("INVALID_RECORDING_STATE", "Upload audio before starting processing.", 409)
        active_jobs = db.scalars(
            select(Job).where(
                Job.user_id == user.id,
                Job.job_type == "audio_processing",
                Job.status.in_(["queued", "running"]),
            )
        ).all()
        active = any(job.request_data.get("recording_id") == recording_id for job in active_jobs)
        if active:
            raise _http_error("DUPLICATE_OPERATION", "Audio processing is already queued for this recording.", 409)
        if _payload.template:
            metadata = dict(recording.audio_metadata or {})
            metadata["template"] = _payload.template
            recording.audio_metadata = metadata
        recording.status = "queued"
        db.commit()
        job = _new_job(db, user.id, "audio_processing", request_data)
        try:
            enqueue_job(db, job, "app.workers.tasks.process_audio")
        except HTTPException:
            recording.status = "uploaded"
            db.commit()
            raise
        response_data = {"recording_id": recording_id, "job_id": job.id, "status": "queued"}
        _finish_idempotency(db, idempotency_record, response_data, 202)
        completed = True
        return success(response_data, code=202)
    finally:
        if not completed:
            _release_idempotency(db, idempotency_record)


async def live_transcribe_ws(
    websocket: WebSocket,
    token: str = "",
    language: str = "",
    diarize: bool = True,
    keyterms: str = "",
):
    if not token:
        await websocket.close(code=4401)
        return
    with SessionLocal() as db:
        try:
            claims = decode_access_token(token)
        except Exception:
            await websocket.close(code=4401)
            return
        session = db.get(TokenSession, claims["jti"])
        now = utc_now()
        expires_at = session.expires_at if session else None
        if expires_at and expires_at.tzinfo is None:
            expires_at = expires_at.replace(tzinfo=timezone.utc)
        if session is None or session.user_id != claims["sub"] or session.revoked_at is not None or expires_at <= now:
            await websocket.close(code=4401)
            return
        user = db.get(User, claims["sub"])
        if user is None or not user.external_processing_consent:
            await websocket.close(code=4403)
            return
        dg_api_key = _user_stt_keys(db, user.id).get("deepgram") or DEEPGRAM_API_KEY
        dg_model = str(_stt_config(db, user_id=user.id).get("model") or DEEPGRAM_MODEL) if _stt_config(db, user_id=user.id).get("provider") == "deepgram" else DEEPGRAM_MODEL
    if not dg_api_key:
        await websocket.close(code=4400)
        return

    await websocket.accept()
    selected_lang = language.strip() or DEEPGRAM_LANGUAGE
    params: list[tuple[str, str]] = [
        ("model", dg_model),
        ("language", selected_lang),
        ("interim_results", "true"),
        ("punctuate", "true"),
        ("endpointing", "300"),
    ]
    if DEEPGRAM_SMART_FORMAT:
        params.append(("smart_format", "true"))
    if diarize:
        params.append(("diarize", "true"))
    if keyterms and "nova-3" in dg_model:
        for term in keyterms.split(",")[:20]:
            cleaned = term.strip()
            if cleaned:
                params.append(("keyterm", cleaned[:80]))

    upstream_url = f"wss://api.deepgram.com/v1/listen?{urlencode(params)}"
    try:
        async with websockets.connect(
            upstream_url,
            additional_headers={"Authorization": f"Token {dg_api_key}"},
            ping_interval=15,
            ping_timeout=15,
        ) as dg_ws:
            async def browser_to_deepgram():
                try:
                    while True:
                        message = await websocket.receive()
                        if message.get("type") == "websocket.disconnect":
                            break
                        if message.get("bytes") is not None:
                            await dg_ws.send(message["bytes"])
                        elif message.get("text") is not None:
                            if "CloseStream" in message["text"]:
                                await dg_ws.send(json.dumps({"type": "CloseStream"}))
                                break
                except WebSocketDisconnect:
                    try:
                        await dg_ws.send(json.dumps({"type": "CloseStream"}))
                    except Exception:
                        pass

            async def deepgram_to_browser():
                try:
                    async for raw in dg_ws:
                        if not isinstance(raw, str):
                            continue
                        payload = json.loads(raw)
                        if payload.get("type") != "Results":
                            continue
                        channel = payload.get("channel") or {}
                        alts = channel.get("alternatives") or []
                        if not alts:
                            continue
                        alt = alts[0]
                        text = (alt.get("transcript") or "").strip()
                        if not text:
                            continue
                        words = alt.get("words") or []
                        raw_speaker = words[0].get("speaker") if words and isinstance(words[0], dict) else None
                        speaker_id = (
                            f"speaker_{int(raw_speaker) + 1}"
                            if diarize and isinstance(raw_speaker, int)
                            else None
                        )
                        start = float(payload.get("start") or 0.0)
                        duration = float(payload.get("duration") or 0.0)
                        languages = alt.get("languages") or []
                        await websocket.send_json(
                            {
                                "type": "transcript",
                                "is_final": bool(payload.get("is_final")),
                                "speech_final": bool(payload.get("speech_final")),
                                "text": text,
                                "speaker_id": speaker_id,
                                "start_time": start,
                                "end_time": start + duration,
                                "language": languages[0] if languages else selected_lang,
                            }
                        )
                except Exception:
                    pass

            await asyncio.gather(browser_to_deepgram(), deepgram_to_browser())
    except (WebSocketDisconnect, websockets.exceptions.ConnectionClosedOK):
        pass
    except Exception as error:
        logger.warning("Live Deepgram WebSocket session ended or failed: %s", type(error).__name__)
    finally:
        try:
            await websocket.close()
        except Exception:
            pass


router = APIRouter()
router.add_api_route("/recordings", create_recording, methods=["POST"], status_code=201)
router.add_api_route("/recordings", list_recordings, methods=["GET"])
router.add_api_route("/recordings/capabilities", get_recording_capabilities, methods=["GET"])
router.add_api_websocket_route("/recordings/live-transcribe", live_transcribe_ws)
router.add_api_route("/recordings/{recording_id}", get_recording, methods=["GET"])
router.add_api_route("/recordings/{recording_id}", update_recording_metadata, methods=["PATCH"])
router.add_api_route("/recordings/{recording_id}", delete_recording, methods=["DELETE"])
router.add_api_route("/recordings/{recording_id}/audio", upload_audio, methods=["PUT"])
router.add_api_route("/recordings/{recording_id}/audio", download_audio, methods=["GET"])
router.add_api_route("/recordings/{recording_id}/process", process_recording, methods=["POST"], status_code=202)
router.add_api_route("/recordings/{recording_id}/mom", generate_recording_mom, methods=["POST"])
