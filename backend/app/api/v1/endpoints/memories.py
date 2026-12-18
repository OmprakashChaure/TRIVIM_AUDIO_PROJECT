from datetime import datetime

from fastapi import APIRouter

from .routes import (
    ALLOWED_MEMORY_TYPES,
    Depends,
    HTTPException,
    Memory,
    MemoryCreate,
    MemoryPatch,
    OPENAI_API_KEY,
    ProviderFailure,
    SearchRequest,
    Session,
    User,
    _http_error,
    _date_range_filters,
    _memory_view,
    _new_job,
    _owned_memory,
    _pagination_offset,
    _pagination_result,
    _record_audit_event,
    _search_candidates,
    _require_external_consent,
    active_embedding_model_name,
    active_embedding_provider,
    build_memory_embedding_text,
    current_user,
    embed_text,
    enqueue_job,
    get_db,
    httpx,
    is_local_embedding_provider,
    iso,
    logger,
    os,
    select,
    success,
)

def list_memories(
    page_size: int = 20,
    page_token: str | None = None,
    memory_type: str | None = None,
    recording_id: str | None = None,
    transcript_id: str | None = None,
    from_date: datetime | None = None,
    to_date: datetime | None = None,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    offset = _pagination_offset(page_size, page_token)
    query = select(Memory).where(Memory.user_id == user.id, Memory.is_deleted.is_(False))
    if memory_type:
        query = query.where(Memory.memory_type == memory_type)
    if recording_id:
        query = query.where(Memory.recording_id == recording_id)
    if transcript_id:
        query = query.where(Memory.transcript_id == transcript_id)
    query = query.where(*_date_range_filters(from_date, to_date, Memory.created_at))
    items = list(db.scalars(query.order_by(Memory.created_at.desc()).offset(offset).limit(page_size + 1)).all())
    data = [_memory_view(item) for item in items]
    return success(_pagination_result(data, page_size, offset))

def create_memory(payload: MemoryCreate, db: Session = Depends(get_db), user: User = Depends(current_user)):
    if payload.memory_type not in ALLOWED_MEMORY_TYPES:
        raise _http_error("INVALID_MEMORY_TYPE", "The requested memory_type is unsupported.", 422)
    memory = Memory(
        user_id=user.id,
        title=payload.title.strip(),
        content=payload.content.strip(),
        summary=payload.summary.strip(),
        memory_type=payload.memory_type,
        topics=payload.topics,
    )
    emb_provider = active_embedding_provider(OPENAI_API_KEY)
    if is_local_embedding_provider(emb_provider) or (user.external_processing_consent and (OPENAI_API_KEY or emb_provider != "unconfigured")):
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
            memory.embedding_model = active_embedding_model_name(OPENAI_API_KEY)
            memory.embedding_status = "indexed" if memory.embedding else "pending"
        except ProviderFailure as error:
            memory.embedding_status = "failed"
            logger.warning("Memory embedding failed: %s", error.code)
        except (httpx.TimeoutException, httpx.RequestError):
            memory.embedding_status = "failed"
            logger.warning("Memory embedding provider request failed.")
    db.add(memory)
    db.commit()
    db.refresh(memory)
    return success(_memory_view(memory), code=201)

def get_memory(memory_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    return success(_memory_view(_owned_memory(db, memory_id, user.id)))

def update_memory(
    memory_id: str,
    payload: MemoryPatch,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    memory = _owned_memory(db, memory_id, user.id)
    changes = payload.model_dump(exclude_unset=True)
    for key, value in changes.items():
        setattr(memory, key, value.strip() if isinstance(value, str) else value)
    if "title" in changes or "content" in changes:
        memory.embedding = None
        memory.embedding_model = None
        memory.embedding_status = "pending"
        emb_provider = active_embedding_provider(OPENAI_API_KEY)
        if is_local_embedding_provider(emb_provider) or (user.external_processing_consent and (OPENAI_API_KEY or emb_provider != "unconfigured")):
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
                memory.embedding_model = active_embedding_model_name(OPENAI_API_KEY)
                memory.embedding_status = "indexed" if memory.embedding else "pending"
            except ProviderFailure as error:
                memory.embedding_status = "failed"
                logger.warning("Memory embedding failed: %s", error.code)
            except (httpx.TimeoutException, httpx.RequestError):
                memory.embedding_status = "failed"
                logger.warning("Memory embedding provider request failed.")
    db.commit()
    return success({"memory_id": memory.id, "status": "updated", "updated_at": iso(memory.updated_at)})

def delete_memory(
    memory_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    memory = _owned_memory(db, memory_id, user.id)
    memory.is_deleted = True
    job = _new_job(db, user.id, "memory_deletion", {"memory_id": memory_id})
    try:
        enqueue_job(db, job, "app.workers.tasks.delete_memory")
    except HTTPException:
        memory.is_deleted = False
        db.commit()
        raise
    _record_audit_event(db, user.id, "memory.deleted", "memory", memory.id)
    return success({"memory_id": memory_id, "status": "deletion_pending", "job_id": job.id}, code=202)

def reindex_memory(
    memory_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    _require_external_consent(user)
    memory = _owned_memory(db, memory_id, user.id)
    job = _new_job(db, user.id, "memory_reindex", {"memory_id": memory.id})
    enqueue_job(db, job, "app.workers.tasks.reindex_memory")
    return success({"memory_id": memory.id, "job_id": job.id, "status": "queued"}, code=202)

def search_memories(payload: SearchRequest, db: Session = Depends(get_db), user: User = Depends(current_user)):
    filters = payload.filters
    results, retrieval_mode = _search_candidates(
        db,
        user,
        payload.query,
        payload.top_k,
        filters.memory_type,
        filters.recording_id,
        filters.transcript_id,
        filters.from_date,
        filters.to_date,
    )
    return success(
        {
            "query": payload.query,
            "retrieval_mode": retrieval_mode,
            "results": [
                {
                    "memory_id": memory.id,
                    "memory_type": memory.memory_type,
                    "embedding_status": memory.embedding_status,
                    "title": memory.title,
                    "content": memory.content,
                    "summary": memory.summary,
                    "topics": memory.topics or [],
                    "relevance_score": score,
                    "source": {
                        "recording_id": memory.recording_id,
                        "transcript_id": memory.transcript_id,
                        "segment_ids": memory.source_segment_ids or [],
                        "start_time": memory.source_start_time,
                        "end_time": memory.source_end_time,
                    },
                    "created_at": iso(memory.created_at),
                }
                for memory, score in results
            ],
        }
    )

router = APIRouter()
router.add_api_route("/memories", list_memories, methods=["GET"])
router.add_api_route("/memories", create_memory, methods=["POST"], status_code=201)
router.add_api_route("/memories/search", search_memories, methods=["POST"])
router.add_api_route("/memories/{memory_id}", get_memory, methods=["GET"])
router.add_api_route("/memories/{memory_id}", update_memory, methods=["PATCH"])
router.add_api_route("/memories/{memory_id}", delete_memory, methods=["DELETE"], status_code=202)
router.add_api_route("/memories/{memory_id}/reindex", reindex_memory, methods=["POST"], status_code=202)
