from datetime import timedelta

from sqlalchemy.orm import Session

from ..api.v1.endpoints.routes import (
    AUDIO_RETENTION_DAYS,
    AuditEvent,
    Conversation,
    EXPORT_DIR,
    HTTPException,
    Job,
    Memory,
    Message,
    OPENAI_API_KEY,
    Path,
    ProviderFailure,
    Recording,
    SQLAlchemyError,
    SessionLocal,
    SystemSetting,
    Transcript,
    UsageEvent,
    User,
    UPLOAD_DIR,
    _complete_job,
    _credential_configured,
    _extract_search_terms,
    _fail_job,
    _field_token_hits,
    _memory_view,
    _provider_config,
    _recording_view,
    _require_external_consent,
    _search_candidates,
    _stt_config,
    _user_has_credential,
    _user_llm_setting_key,
    _user_provider_keys,
    _user_stt_keys,
    _user_stt_setting_key,
    conversations,
    embed_text,
    extract_memories,
    generate_text,
    httpx,
    iso,
    json,
    logger,
    memories,
    os,
    recordings,
    resolved_asr_provider,
    select,
    transcribe_audio,
    transcripts,
    utc_now,
    zipfile,
)
from ..core.config import HUGGINGFACE_API_KEY
from ..core.storage import read_decrypted_file, storage_encryption_active, write_encrypted_file
from ..modules.agents.orchestrator import run_agent_workflow
from ..modules.embeddings.service import (
    active_embedding_model_name,
    active_embedding_provider,
    build_memory_embedding_text,
    is_local_embedding_provider,
)
from ..modules.llm_providers.base import pop_last_token_usage, strip_json_fences, use_provider_api_keys, use_stt_provider_override
from ..modules.memory.service import build_deterministic_mom, generate_meeting_mom
from ..modules.usage.service import record_usage_event

def _audio_processing_job(job_id: str) -> None:
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        if job is None or job.status == "completed":
            return
        recording = db.get(Recording, job.request_data["recording_id"])
        user = db.get(User, job.user_id)
        if recording is None or user is None or (recording.transcript is None and not recording.audio_path):
            _fail_job(db, job, "RESOURCE_NOT_FOUND", "The recording audio is no longer available.")
            return
        job.status = "running"
        job.progress = 0.05
        db.commit()
        try:
            _require_external_consent(user)
            transcript = recording.transcript
            if transcript is None:
                audio_path = Path(recording.audio_path)
                language = job.request_data.get("language")
                keyterms = job.request_data.get("keyterms")
                stt_cfg = _stt_config(db, user_id=user.id)
                stt_keys = _user_stt_keys(db, user.id)
                stt_provider_override = stt_cfg.get("provider") if stt_cfg.get("explicit") else None
                stt_model_override = stt_cfg.get("model") if stt_cfg.get("explicit") else None
                with use_provider_api_keys(stt_keys), use_stt_provider_override(stt_provider_override, stt_model_override):
                    if language or keyterms:
                        transcription = transcribe_audio(
                            audio_path,
                            recording.content_type,
                            bool(job.request_data.get("enable_diarization")),
                            language=language,
                            keyterms=keyterms,
                        )
                    else:
                        transcription = transcribe_audio(
                            audio_path,
                            recording.content_type,
                            bool(job.request_data.get("enable_diarization")),
                        )
                transcript = Transcript(
                    user_id=user.id,
                    recording_id=recording.id,
                    language=transcription.get("language"),
                    full_text=transcription["text"],
                    segments=transcription["segments"],
                    processing_status="completed",
                )
                db.add(transcript)
                recording.status = "transcribed"
                if transcription.get("duration_seconds") is not None:
                    recording.duration_seconds = transcription["duration_seconds"]
                job.progress = 0.55
                db.commit()
                db.refresh(transcript)
                used_asr_provider = stt_provider_override or resolved_asr_provider()
                record_usage_event(
                    db,
                    user.id,
                    "transcription",
                    used_asr_provider,
                    str(transcription.get("language") or "auto"),
                    float(transcription.get("duration_seconds") or recording.duration_seconds or 0.0),
                    0.0,
                    unit_type="seconds",
                )
            else:
                recording.status = "transcribed"
                job.progress = 0.55
                db.commit()
        except HTTPException as error:
            _fail_job(db, job, error.detail["code"], error.detail["message"])
            recording.status = "failed"
            db.commit()
            return
        except ProviderFailure as error:
            _fail_job(db, job, error.code, str(error))
            recording.status = "failed"
            db.commit()
            return
        except (httpx.TimeoutException, httpx.RequestError) as error:
            logger.warning("Audio transcription provider request failed: %s", type(error).__name__)
            _fail_job(db, job, "ASR_PROCESSING_FAILED", "The speech-recognition provider could not complete the request.")
            recording.status = "failed"
            db.commit()
            return
        except OSError:
            _fail_job(db, job, "AUDIO_UPLOAD_FAILED", "The uploaded audio file is no longer readable.")
            recording.status = "failed"
            db.commit()
            return

        db.refresh(user)
        if not user.external_processing_consent:
            _fail_job(
                db,
                job,
                "EXTERNAL_PROCESSING_CONSENT_REQUIRED",
                "External AI processing consent was disabled before memory extraction.",
            )
            return

        config = _provider_config(db, user_id=user.id)
        provider_has_key = _user_has_credential(config["provider"], db, user.id)
        user_keys = _user_provider_keys(db, user.id)
        if not config.get("enabled", True):
            if not provider_has_key:
                recording.status = "transcribed"
                _complete_job(
                    db,
                    job,
                    {
                        "recording_id": recording.id,
                        "transcript_id": transcript.id,
                        "memory_ids": [],
                        "embedding_status": "skipped",
                        "extraction_skipped": True,
                    },
                )
                return
            _fail_job(db, job, "LLM_PROVIDER_UNAVAILABLE", "The configured LLM provider is disabled.")
            return
        try:
            template = job.request_data.get("template")
            raw_speakers = (recording.audio_metadata or {}).get("speaker_names")
            speaker_names = raw_speakers if isinstance(raw_speakers, dict) and raw_speakers else None
            extract_kwargs: dict[str, object] = {}
            if template and template != "executive":
                extract_kwargs["template"] = template
            if speaker_names:
                extract_kwargs["speaker_names"] = speaker_names
            with use_provider_api_keys(user_keys):
                extracted = extract_memories(
                    transcript.full_text,
                    config["provider"],
                    config["model"],
                    transcript.segments,
                    **extract_kwargs,
                )
            llm_usage = pop_last_token_usage()
            record_usage_event(
                db,
                user.id,
                "memory_extraction",
                config["provider"],
                config["model"],
                float((llm_usage or {}).get("input_tokens") or max(len(transcript.full_text) // 4, 1)),
                float((llm_usage or {}).get("output_tokens") or max(len(str(extracted)) // 4, 1)),
                unit_type="tokens",
            )
        except ProviderFailure as error:
            if not provider_has_key and error.code in {"LLM_PROVIDER_AUTH_FAILED", "LLM_PROVIDER_UNAVAILABLE"}:
                recording.status = "transcribed"
                _complete_job(
                    db,
                    job,
                    {
                        "recording_id": recording.id,
                        "transcript_id": transcript.id,
                        "memory_ids": [],
                        "embedding_status": "skipped",
                        "extraction_skipped": True,
                    },
                )
                return
            if error.code in {"INVALID_PROVIDER_RESPONSE", "LLM_PROVIDER_UNAVAILABLE"}:
                rec_meta = dict(recording.audio_metadata or {})
                rec_date = recording.started_at or recording.created_at
                date_label = rec_date.strftime("%A, %b %d, %Y %I:%M %p") if rec_date else ""
                rec_meta["mom"] = build_deterministic_mom(
                    recording.title,
                    date_label,
                    transcript.full_text,
                    source_segments=transcript.segments,
                    speaker_names=speaker_names,
                    memories=[],
                )
                recording.audio_metadata = rec_meta
                recording.status = "transcribed"
                _complete_job(
                    db,
                    job,
                    {
                        "recording_id": recording.id,
                        "transcript_id": transcript.id,
                        "memory_ids": [],
                        "embedding_status": "skipped",
                        "extraction_skipped": True,
                    },
                )
                return
            _fail_job(db, job, error.code, str(error))
            recording.status = "transcribed"
            db.commit()
            return
        except (httpx.TimeoutException, httpx.RequestError):
            _fail_job(db, job, "MEMORY_EXTRACTION_FAILED", "The configured LLM provider could not complete memory extraction.")
            recording.status = "transcribed"
            db.commit()
            return

        created_memories: list[str] = []
        embedding_statuses: list[str] = []
        embedding_failure: ProviderFailure | None = None
        segments_by_id = {
            str(segment.get("segment_id", index)): segment
            for index, segment in enumerate(transcript.segments or [])
            if isinstance(segment, dict)
        }
        for item in extracted["memories"]:
            cited_segments = [
                segments_by_id[segment_id]
                for segment_id in item.get("source_segment_ids", [])
                if segment_id in segments_by_id
            ]
            start_times = [
                float(segment["start_time"])
                for segment in cited_segments
                if isinstance(segment.get("start_time"), (int, float))
            ]
            end_times = [
                float(segment["end_time"])
                for segment in cited_segments
                if isinstance(segment.get("end_time"), (int, float))
            ]
            per_memory_summary = (
                item.get("summary")
                or (
                    extracted["summary"]
                    if len(extracted["memories"]) == 1
                    else item["content"][:240]
                )
            )
            memory = Memory(
                user_id=user.id,
                recording_id=recording.id,
                transcript_id=transcript.id,
                memory_type=item["memory_type"],
                title=item["title"],
                content=item["content"],
                summary=per_memory_summary,
                topics=item["topics"],
                entities=item["entities"],
                decisions=item["decisions"],
                action_items=item["action_items"],
                source_segment_ids=item.get("source_segment_ids", []),
                source_start_time=min(start_times) if start_times else None,
                source_end_time=max(end_times) if end_times else None,
            )
            emb_provider = active_embedding_provider(OPENAI_API_KEY)
            can_embed = is_local_embedding_provider(emb_provider) or (
                user.external_processing_consent
                and (
                    (emb_provider == "openai" and bool(OPENAI_API_KEY))
                    or (emb_provider in {"huggingface", "qwen3"} and bool(HUGGINGFACE_API_KEY))
                )
            )
            if can_embed:
                try:
                    memory.embedding = embed_text(
                        build_memory_embedding_text(
                            memory.title,
                            memory.content,
                            topics=memory.topics,
                            entities=memory.entities,
                            decisions=memory.decisions,
                            action_items=memory.action_items,
                        )
                    )
                    if memory.embedding:
                        memory.embedding_model = active_embedding_model_name(OPENAI_API_KEY)
                        memory.embedding_status = "indexed"
                except ProviderFailure as error:
                    embedding_failure = error
                    memory.embedding_status = "failed"
                except (httpx.TimeoutException, httpx.RequestError):
                    embedding_failure = ProviderFailure(
                        "EMBEDDING_GENERATION_FAILED",
                        "The embedding provider could not complete the request.",
                    )
                    memory.embedding_status = "failed"
            db.add(memory)
            db.flush()
            created_memories.append(memory.id)
            embedding_statuses.append(memory.embedding_status)

        rec_meta = dict(recording.audio_metadata or {})
        rec_date = recording.started_at or recording.created_at
        date_label = rec_date.strftime("%A, %b %d, %Y %I:%M %p") if rec_date else ""
        if provider_has_key and config.get("enabled", True) and user.external_processing_consent:
            try:
                with use_provider_api_keys(user_keys):
                    rec_meta["mom"] = generate_meeting_mom(
                        recording.title,
                        date_label,
                        transcript.full_text,
                        provider=config["provider"],
                        model=config["model"],
                        source_segments=transcript.segments,
                        speaker_names=speaker_names,
                        memories=extracted["memories"],
                    )
            except Exception:
                rec_meta["mom"] = build_deterministic_mom(
                    recording.title,
                    date_label,
                    transcript.full_text,
                    source_segments=transcript.segments,
                    speaker_names=speaker_names,
                    memories=extracted["memories"],
                )
        else:
            rec_meta["mom"] = build_deterministic_mom(
                recording.title,
                date_label,
                transcript.full_text,
                source_segments=transcript.segments,
                speaker_names=speaker_names,
                memories=extracted["memories"],
            )
        recording.audio_metadata = rec_meta
        recording.status = "completed"
        result = {
            "recording_id": recording.id,
            "transcript_id": transcript.id,
            "memory_ids": created_memories,
            "embedding_status": (
                "failed"
                if embedding_failure
                else "not_applicable"
                if not embedding_statuses
                else "pending"
                if "pending" in embedding_statuses
                else "indexed"
            ),
        }
        if embedding_failure:
            result["embedding_error_code"] = embedding_failure.code
        _complete_job(db, job, result)
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Database failure while processing audio job %s.", job_id)
        job = db.get(Job, job_id)
        if job:
            _fail_job(db, job, "JOB_EXECUTION_FAILED", "A database failure interrupted audio processing.")
    finally:
        db.close()

def _contextualize_search_query(
    question: str,
    history: list[dict[str, str]],
    provider: str,
    model: str,
    has_credential: bool | None = None,
) -> str:
    cred_ok = _credential_configured(provider) if has_credential is None else has_credential
    if len(history) <= 1 or not cred_ok:
        return question
    prior_turns = history[:-1][-6:]
    system = (
        "Rewrite the user's latest question into a concise standalone search query for retrieving personal "
        "meeting notes and memories, resolving any pronouns or references from the prior turns. "
        "Return ONLY the rewritten search query text (no quotes or explanation)."
    )
    prompt = json.dumps({"prior_turns": prior_turns, "latest_question": question}, ensure_ascii=False)
    try:
        rewritten = generate_text([{"role": "user", "content": prompt}], system, provider, model).strip()
    except Exception:
        return question
    if not rewritten or len(rewritten) > 300:
        return question
    return rewritten


def _format_memory_context(db: Session, results: list[tuple[Memory, float]]) -> str:
    recording_ids = {memory.recording_id for memory, _score in results if memory.recording_id}
    recordings_by_id: dict[str, Recording] = {}
    if recording_ids:
        rows = db.scalars(select(Recording).where(Recording.id.in_(recording_ids))).all()
        recordings_by_id = {row.id: row for row in rows}

    blocks: list[str] = []
    for memory, _score in results:
        meta_parts = [f"memory_id={memory.id}", f"type={memory.memory_type}"]
        rec = recordings_by_id.get(memory.recording_id) if memory.recording_id else None
        if rec is not None:
            meta_parts.append(f'recording="{rec.title}"')
            rec_date = rec.started_at or rec.created_at
            if rec_date is not None:
                meta_parts.append(f"date={rec_date.date().isoformat()}")
        if memory.source_start_time is not None and memory.source_end_time is not None:
            meta_parts.append(f"time={memory.source_start_time:.1f}s-{memory.source_end_time:.1f}s")
        lines = [f"[{'; '.join(meta_parts)}] {memory.title}", memory.content]
        for label, values in (
            ("Topics", memory.topics),
            ("Entities", memory.entities),
            ("Decisions", memory.decisions),
            ("Action items", memory.action_items),
        ):
            if values:
                lines.append(f"{label}: {', '.join(str(item) for item in values)}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def _search_transcript_snippets(db: Session, user: User, query: str, limit: int = 4) -> str:
    terms = _extract_search_terms(query)
    if not terms:
        return ""
    rows = list(
        db.execute(
            select(Recording, Transcript)
            .join(Transcript, Transcript.recording_id == Recording.id)
            .where(Recording.user_id == user.id)
            .order_by(Recording.created_at.desc())
            .limit(50)
        ).all()
    )
    query_lower = query.lower()
    wants_summary = any(w in query_lower for w in ("mom", "minutes", "summary", "summarize", "recap", "overview", "meeting"))
    scored_segments: list[tuple[float, str]] = []
    scored_recordings: list[tuple[float, Recording, Transcript]] = []

    for rec, transcript in rows:
        speaker_names = (rec.audio_metadata or {}).get("speaker_names") or {}
        rec_date = rec.started_at or rec.created_at
        weekday = rec_date.strftime("%A") if rec_date is not None else ""
        date_part = f"; date={rec_date.date().isoformat()} ({weekday})" if rec_date is not None else ""
        meta_blob = f"{rec.title} {weekday} {rec_date.date().isoformat() if rec_date else ''} {transcript.full_text or ''}"
        rec_hits = _field_token_hits(meta_blob, terms)
        if rec_hits >= 1.0:
            scored_recordings.append((rec_hits, rec, transcript))

        segments = transcript.segments or []
        if segments:
            for seg in segments:
                if not isinstance(seg, dict):
                    continue
                seg_text = str(seg.get("text") or "").strip()
                if not seg_text:
                    continue
                hits = _field_token_hits(f"{rec.title} {weekday} {seg_text}", terms)
                if hits < 1.0:
                    continue
                start_t = seg.get("start_time")
                end_t = seg.get("end_time")
                time_part = (
                    f"; time={float(start_t):.1f}s-{float(end_t):.1f}s"
                    if isinstance(start_t, (int, float)) and isinstance(end_t, (int, float))
                    else ""
                )
                raw_spk = seg.get("speaker_id")
                spk_part = ""
                if isinstance(raw_spk, str) and raw_spk.strip():
                    spk_label = speaker_names.get(raw_spk.strip(), raw_spk.strip()) if isinstance(speaker_names, dict) else raw_spk.strip()
                    spk_part = f"; speaker={spk_label}"
                snippet = f'[transcript_snippet; recording="{rec.title}"{date_part}{time_part}{spk_part}] {seg_text}'
                scored_segments.append((hits, snippet))
        elif transcript.full_text and rec_hits >= 1.0:
            snippet = f'[transcript_snippet; recording="{rec.title}"{date_part}] {transcript.full_text[:600]}'
            scored_segments.append((rec_hits, snippet))

    scored_segments.sort(key=lambda item: item[0], reverse=True)
    scored_recordings.sort(key=lambda item: item[0], reverse=True)
    lines = [snippet for _score, snippet in scored_segments[:limit]]

    if scored_recordings and (wants_summary or len(lines) < limit):
        _top_score, top_rec, top_tr = scored_recordings[0]
        if top_tr.full_text:
            rec_date = top_rec.started_at or top_rec.created_at
            weekday = rec_date.strftime("%A") if rec_date is not None else ""
            date_part = f"; date={rec_date.date().isoformat()} ({weekday})" if rec_date is not None else ""
            excerpt = top_tr.full_text.strip()[:3500]
            full_entry = f'[transcript_full; recording="{top_rec.title}"{date_part}] {excerpt}'
            if full_entry not in lines:
                lines.append(full_entry)

    return "\n".join(lines)


def _search_past_chat_snippets(
    db: Session,
    user: User,
    current_conversation_id: str,
    query: str,
    limit: int = 4,
) -> str:
    query_lower = query.lower()
    terms = _extract_search_terms(query)
    asks_past_chat = any(
        phrase in query_lower
        for phrase in ("last chat", "previous chat", "last conversation", "previous conversation", "we discussed", "earlier chat")
    )
    past_convs = list(
        db.scalars(
            select(Conversation)
            .where(Conversation.user_id == user.id, Conversation.id != current_conversation_id)
            .order_by(Conversation.created_at.desc())
            .limit(10)
        ).all()
    )
    if not past_convs:
        return ""
    conv_by_id = {conv.id: conv for conv in past_convs}
    past_msgs = list(
        db.scalars(
            select(Message)
            .where(Message.user_id == user.id, Message.conversation_id.in_(list(conv_by_id)))
            .order_by(Message.created_at.desc())
            .limit(60)
        ).all()
    )
    if not past_msgs:
        return ""
    if asks_past_chat:
        recent_slice = list(reversed(past_msgs[:limit]))
        return "\n".join(
            f'[past_conversation; title="{conv_by_id[m.conversation_id].title}"; date={m.created_at.date().isoformat()}] {m.role}: {m.content[:300]}'
            for m in recent_slice
        )
    scored: list[tuple[float, Message]] = []
    for m in past_msgs:
        hits = _field_token_hits(m.content, terms)
        if hits >= 1.0:
            scored.append((hits, m))
    scored.sort(key=lambda item: item[0], reverse=True)
    return "\n".join(
        f'[past_conversation; title="{conv_by_id[m.conversation_id].title}"; date={m.created_at.date().isoformat()}] {m.role}: {m.content[:300]}'
        for _score, m in scored[:limit]
    )


def _is_assistant_meta_question(question: str) -> bool:
    q = question.strip().lower()
    return any(
        phrase in q
        for phrase in ("who are you", "what are you", "what can you do", "what you can do", "how can you help")
    )


def _chat_processing_job(job_id: str) -> None:
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        if job is None or job.status == "completed":
            return
        user = db.get(User, job.user_id)
        conversation = db.get(Conversation, job.request_data["conversation_id"])
        if user is None or conversation is None:
            _fail_job(db, job, "RESOURCE_NOT_FOUND", "The conversation is no longer available.")
            return
        job.status = "running"
        job.progress = 0.1
        db.commit()
        if not user.external_processing_consent:
            _fail_job(
                db,
                job,
                "EXTERNAL_PROCESSING_CONSENT_REQUIRED",
                "External AI processing consent was disabled before this request ran.",
            )
            return
        config = _provider_config(db, user_id=user.id)
        if not config.get("enabled", True):
            _fail_job(db, job, "LLM_PROVIDER_UNAVAILABLE", "The configured LLM provider is disabled.")
            return
        user_keys = _user_provider_keys(db, user.id)
        has_cred = _user_has_credential(config["provider"], db, user.id)
        question = job.request_data["message"]
        try:
            recent = list(
                db.scalars(
                    select(Message)
                    .where(Message.conversation_id == conversation.id)
                    .order_by(Message.created_at.desc())
                    .limit(12)
                ).all()
            )
            history = [
                {"role": message.role, "content": message.content}
                for message in reversed(recent)
            ]
            with use_provider_api_keys(user_keys):
                search_query = _contextualize_search_query(
                    question, history, config["provider"], config["model"], has_credential=has_cred
                )
            results, retrieval_mode = _search_candidates(
                db,
                user,
                search_query,
                8,
                job.request_data.get("memory_type"),
            )
            sources = [
                {
                    "memory_id": memory.id,
                    "recording_id": memory.recording_id,
                    "transcript_id": memory.transcript_id,
                }
                for memory, _score in results
            ]
            memory_context = _format_memory_context(db, results) if results else ""
            transcript_context = _search_transcript_snippets(db, user, search_query, limit=4)
            past_chat_context = _search_past_chat_snippets(db, user, conversation.id, search_query, limit=4)
            if (
                not results
                and not transcript_context
                and not past_chat_context
                and not _is_assistant_meta_question(question)
                and not any(message.role == "assistant" for message in recent)
            ):
                answer = "I don't have enough information in your saved memories to answer that."
                assistant = Message(
                    user_id=user.id,
                    conversation_id=conversation.id,
                    role="assistant",
                    content=answer,
                    sources=[],
                )
                db.add(assistant)
                db.flush()
                _complete_job(
                    db,
                    job,
                    {
                        "conversation_id": conversation.id,
                        "message_id": assistant.id,
                        "role": "assistant",
                        "content": answer,
                        "sources": [],
                        "provider": config["provider"],
                        "model": config["model"],
                        "retrieval_mode": retrieval_mode,
                    },
                )
                return
            context_sections = []
            if memory_context:
                context_sections.append(f"Retrieved memories:\n{memory_context}")
            if transcript_context:
                context_sections.append(f"Supplemental transcript excerpts:\n{transcript_context}")
            if past_chat_context:
                context_sections.append(f"Past conversation excerpts:\n{past_chat_context}")
            combined_context = "\n\n".join(context_sections) or "[No matching memories found]"
            system = (
                "You are Trivim, the user's Personal AI Memory Assistant (helping record/transcribe meetings, ingest notes, "
                "extract structured memories, generate Minutes of Meeting / MoM, and answer grounded questions). "
                "For factual questions about the user's meetings, notes, or conversations, answer ONLY from the supplied "
                "retrieved memories, supplemental transcript excerpts, past conversation excerpts, and the current conversation history. "
                "Be thorough and precise: cite concrete dates, speakers, decisions, and action items when present, and format clean MoMs when requested. "
                "If the user asks about your identity or capabilities as Memo, answer clearly and concisely. "
                "If personal context is missing for a factual personal question, clearly state that you do not have enough information. "
                "Return ONLY valid JSON with keys answer and source_memory_ids. "
                "source_memory_ids must be a list containing only the [memory_id=...] strings that directly support your answer "
                "(use [] if none directly apply). "
                f"Context:\n{combined_context}"
            )
            with use_provider_api_keys(user_keys):
                answer_text = generate_text(history, system, config["provider"], config["model"])
            llm_usage = pop_last_token_usage()
            record_usage_event(
                db,
                user.id,
                "chat_answer",
                config["provider"],
                config["model"],
                float((llm_usage or {}).get("input_tokens") or max(len(system) // 4, 1)),
                float((llm_usage or {}).get("output_tokens") or max(len(answer_text) // 4, 1)),
                unit_type="tokens",
            )
            try:
                answer_data = json.loads(strip_json_fences(answer_text))
            except json.JSONDecodeError as error:
                raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The LLM provider did not return valid answer JSON.") from error
            answer = answer_data.get("answer")
            source_ids = answer_data.get("source_memory_ids")
            permitted_ids = {source["memory_id"] for source in sources}
            if not isinstance(answer, str) or not answer.strip():
                raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The LLM provider response did not match the answer schema.")
            raw_source_ids = source_ids if isinstance(source_ids, list) else []
            normalized_ids: set[str] = set()
            for raw_id in raw_source_ids:
                if not isinstance(raw_id, str):
                    continue
                cleaned_id = raw_id.strip().strip("[]")
                if cleaned_id.startswith("memory_id="):
                    cleaned_id = cleaned_id.split("=", 1)[1].split(";", 1)[0].strip()
                if cleaned_id in permitted_ids:
                    normalized_ids.add(cleaned_id)
            cited_sources = [source for source in sources if source["memory_id"] in normalized_ids]
        except ProviderFailure as error:
            _fail_job(db, job, error.code, str(error))
            return
        except (httpx.TimeoutException, httpx.RequestError):
            _fail_job(db, job, "LLM_PROVIDER_TIMEOUT", "The configured LLM provider could not complete the request.")
            return

        assistant = Message(
            user_id=user.id,
            conversation_id=conversation.id,
            role="assistant",
            content=answer.strip(),
            sources=cited_sources,
        )
        db.add(assistant)
        db.flush()
        _complete_job(
            db,
            job,
            {
                "conversation_id": conversation.id,
                "message_id": assistant.id,
                "role": "assistant",
                "content": answer.strip(),
                "sources": cited_sources,
                "provider": config["provider"],
                "model": config["model"],
                "retrieval_mode": retrieval_mode,
            },
        )
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Database failure while processing chat job %s.", job_id)
        job = db.get(Job, job_id)
        if job:
            _fail_job(db, job, "JOB_EXECUTION_FAILED", "A database failure interrupted answer generation.")
    finally:
        db.close()

def _delete_memory_job(job_id: str) -> None:
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        if job is None or job.status == "completed":
            return
        job.status = "running"
        db.commit()
        memory = db.get(Memory, job.request_data["memory_id"])
        if memory:
            db.delete(memory)
            db.flush()
        _complete_job(db, job, {"memory_id": job.request_data["memory_id"], "status": "deleted"})
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Database failure while deleting memory for job %s.", job_id)
        job = db.get(Job, job_id)
        if job:
            _fail_job(db, job, "DATA_DELETION_FAILED", "A database failure interrupted memory deletion.")
    finally:
        db.close()

def _reindex_memory_job(job_id: str) -> None:
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        if job is None or job.status == "completed":
            return
        memory = db.get(Memory, job.request_data["memory_id"])
        user = db.get(User, job.user_id)
        if memory is None or user is None or memory.user_id != job.user_id or memory.is_deleted:
            _fail_job(db, job, "RESOURCE_NOT_FOUND", "The memory is no longer available for indexing.")
            return
        emb_provider = active_embedding_provider(OPENAI_API_KEY)
        try:
            if not is_local_embedding_provider(emb_provider):
                _require_external_consent(user)
            vector = embed_text(
                build_memory_embedding_text(
                    memory.title,
                    memory.content,
                    topics=memory.topics,
                    entities=memory.entities,
                    decisions=memory.decisions,
                    action_items=memory.action_items,
                )
            )
            if not vector:
                _fail_job(db, job, "EMBEDDING_PROVIDER_AUTH_FAILED", "Configure an embedding provider to re-index memories.")
                return
        except HTTPException as error:
            _fail_job(db, job, error.detail["code"], error.detail["message"])
            return
        except ProviderFailure as error:
            memory.embedding_status = "failed"
            db.commit()
            _fail_job(db, job, error.code, str(error))
            return
        except (httpx.TimeoutException, httpx.RequestError):
            memory.embedding_status = "failed"
            db.commit()
            _fail_job(db, job, "EMBEDDING_GENERATION_FAILED", "The embedding provider could not complete the request.")
            return
        memory.embedding = vector
        memory.embedding_model = active_embedding_model_name(OPENAI_API_KEY)
        memory.embedding_status = "indexed"
        _complete_job(db, job, {"memory_id": memory.id, "embedding_status": memory.embedding_status})
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Database failure while re-indexing memory for job %s.", job_id)
        job = db.get(Job, job_id)
        if job:
            _fail_job(db, job, "EMBEDDING_GENERATION_FAILED", "A database failure interrupted memory indexing.")
    finally:
        db.close()

def _export_job(job_id: str) -> None:
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        if job is None or job.status == "completed":
            return
        job.status = "running"
        job.progress = 0.1
        db.commit()
        recordings = list(db.scalars(select(Recording).where(Recording.user_id == job.user_id)).all())
        transcripts = list(db.scalars(select(Transcript).where(Transcript.user_id == job.user_id)).all())
        memories = list(
            db.scalars(
                select(Memory).where(Memory.user_id == job.user_id, Memory.is_deleted.is_(False))
            ).all()
        )
        conversations = list(db.scalars(select(Conversation).where(Conversation.user_id == job.user_id)).all())
        messages = list(db.scalars(select(Message).where(Message.user_id == job.user_id)).all())
        audit_events = list(
            db.scalars(
                select(AuditEvent)
                .where(AuditEvent.user_id == job.user_id)
                .order_by(AuditEvent.created_at.asc())
            ).all()
        )
        export_path = EXPORT_DIR / f"{job.id}.zip"
        export_data = {
            "exported_at": iso(utc_now()),
            "recordings": [_recording_view(item) for item in recordings],
            "transcripts": [
                {
                    "transcript_id": item.id,
                    "recording_id": item.recording_id,
                    "language": item.language,
                    "full_text": item.full_text,
                    "segments": item.segments,
                }
                for item in transcripts
            ],
            "memories": [_memory_view(item) for item in memories],
            "conversations": [
                {"conversation_id": item.id, "title": item.title, "created_at": iso(item.created_at)}
                for item in conversations
            ],
            "messages": [
                {"message_id": item.id, "conversation_id": item.conversation_id, "role": item.role, "content": item.content, "sources": item.sources}
                for item in messages
            ],
            "audit_events": [
                {
                    "event_type": item.event_type,
                    "resource_type": item.resource_type,
                    "resource_id": item.resource_id,
                    "details": item.details or {},
                    "created_at": iso(item.created_at),
                }
                for item in audit_events
            ],
        }
        with zipfile.ZipFile(export_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            archive.writestr("user-data.json", json.dumps(export_data, ensure_ascii=False, indent=2))
            for recording in recordings:
                if recording.audio_path and Path(recording.audio_path).is_file():
                    audio_bytes = read_decrypted_file(Path(recording.audio_path))
                    archive.writestr(f"audio/{recording.id}{Path(recording.audio_path).suffix}", audio_bytes)
        if storage_encryption_active():
            write_encrypted_file(export_path, export_path.read_bytes())
        _complete_job(db, job, {"export_id": job.id, "download_path": str(export_path)})
    except (OSError, zipfile.BadZipFile) as error:
        logger.exception("Failed to create export archive for job %s.", job_id)
        job = db.get(Job, job_id)
        if job:
            _fail_job(db, job, "EXPORT_FAILED", str(error))
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Database failure while exporting data for job %s.", job_id)
        job = db.get(Job, job_id)
        if job:
            _fail_job(db, job, "EXPORT_FAILED", "A database failure interrupted data export.")
    finally:
        db.close()

def _delete_user_data_job(job_id: str) -> None:
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        if job is None or job.status == "completed":
            return
        job.status = "running"
        job.progress = 0.1
        db.commit()
        user_id = job.user_id
        recordings = list(db.scalars(select(Recording).where(Recording.user_id == user_id)).all())
        audio_paths = [Path(recording.audio_path) for recording in recordings if recording.audio_path]
        previous_jobs = db.scalars(select(Job).where(Job.user_id == user_id, Job.id != job.id)).all()
        for previous_job in previous_jobs:
            if previous_job.job_type == "user_data_export":
                (EXPORT_DIR / f"{previous_job.id}.zip").unlink(missing_ok=True)
        db.query(Job).filter(Job.user_id == user_id, Job.id != job.id).delete(synchronize_session=False)
        db.query(UsageEvent).filter(UsageEvent.user_id == user_id).delete(synchronize_session=False)
        db.query(Message).filter(Message.user_id == user_id).delete(synchronize_session=False)
        db.query(Conversation).filter(Conversation.user_id == user_id).delete(synchronize_session=False)
        db.query(Memory).filter(Memory.user_id == user_id).delete(synchronize_session=False)
        db.query(Transcript).filter(Transcript.user_id == user_id).delete(synchronize_session=False)
        db.query(Recording).filter(Recording.user_id == user_id).delete(synchronize_session=False)
        db.query(SystemSetting).filter(
            SystemSetting.key.in_([_user_llm_setting_key(user_id), _user_stt_setting_key(user_id)])
        ).delete(synchronize_session=False)
        user = db.get(User, user_id)
        if user:
            user.external_processing_consent = False
        db.flush()
        for audio_path in audio_paths:
            if audio_path.is_file():
                audio_path.unlink()
        _complete_job(db, job, {"status": "deleted"})
    except (OSError, SQLAlchemyError):
        db.rollback()
        logger.exception("Failed to delete user data for job %s.", job_id)
        job = db.get(Job, job_id)
        if job:
            _fail_job(db, job, "DATA_DELETION_FAILED", "The deletion job could not remove all associated records.")
    finally:
        db.close()


def _agent_run_job(job_id: str) -> None:
    db = SessionLocal()
    try:
        job = db.get(Job, job_id)
        if job is None or job.status == "completed":
            return
        user = db.get(User, job.user_id)
        if user is None:
            _fail_job(db, job, "USER_NOT_FOUND", "User account no longer exists.")
            return
        job.status = "running"
        job.progress = 0.25
        db.commit()

        config = _provider_config(db, user_id=user.id)
        provider = str(config.get("provider") or "groq")
        model = str(config.get("model") or "openai/gpt-oss-20b")
        user_keys = _user_provider_keys(db, user.id)
        if _user_has_credential(provider, db, user.id):
            try:
                _require_external_consent(user)
            except HTTPException as error:
                _fail_job(db, job, error.detail["code"], error.detail["message"])
                return

        with use_provider_api_keys(user_keys):
            outcome = run_agent_workflow(db, user, job, provider, model)
        if outcome.get("status") == "awaiting_approval":
            return

        _complete_job(db, job, outcome)
    except ProviderFailure as error:
        logger.warning("Agent run provider failure for job %s: %s", job_id, error)
        job = db.get(Job, job_id)
        if job:
            _fail_job(db, job, error.code, str(error))
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Database failure during agent run for job %s.", job_id)
        job = db.get(Job, job_id)
        if job:
            _fail_job(db, job, "AGENT_EXECUTION_FAILED", "A database failure interrupted the agent run.")
    finally:
        db.close()


def _cleanup_expired_audio() -> int:
    db = SessionLocal()
    try:
        cutoff = utc_now() - timedelta(days=AUDIO_RETENTION_DAYS)
        active_recording_ids = {
            str(job.request_data.get("recording_id"))
            for job in db.scalars(
                select(Job).where(
                    Job.job_type == "audio_processing",
                    Job.status.in_(["queued", "running"]),
                )
            ).all()
            if job.request_data.get("recording_id")
        }
        due_recordings = db.scalars(
            select(Recording).where(
                Recording.audio_path.is_not(None),
                Recording.audio_uploaded_at.is_not(None),
                Recording.audio_uploaded_at <= cutoff,
            )
        ).all()
        purged = 0
        upload_root = UPLOAD_DIR.resolve()
        for recording in due_recordings:
            if recording.id in active_recording_ids or recording.status in {
                "queued",
                "processing",
                "transcribing",
                "extracting",
            }:
                continue
            audio_path = Path(recording.audio_path)
            resolved_path = audio_path.resolve()
            if not resolved_path.is_relative_to(upload_root):
                logger.error("Skipped expired audio outside the upload directory for recording %s.", recording.id)
                continue
            try:
                if resolved_path.is_file():
                    resolved_path.unlink()
            except OSError:
                logger.exception("Could not remove expired audio for recording %s.", recording.id)
                continue
            recording.audio_path = None
            recording.file_size = None
            if recording.status == "uploaded":
                recording.status = "audio_expired"
            db.add(
                AuditEvent(
                    user_id=recording.user_id,
                    event_type="recording.audio_expired",
                    resource_type="recording",
                    resource_id=recording.id,
                    details={"retention_days": AUDIO_RETENTION_DAYS},
                )
            )
            purged += 1
        db.commit()
        logger.info("Removed raw audio for %s expired recording(s).", purged)
        return purged
    except SQLAlchemyError:
        db.rollback()
        logger.exception("Database failure while cleaning expired audio.")
        raise
    finally:
        db.close()
