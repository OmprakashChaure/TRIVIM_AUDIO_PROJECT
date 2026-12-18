from fastapi import APIRouter

from .routes import (
    Any,
    Conversation,
    ConversationCreate,
    Depends,
    Header,
    Message,
    QuestionRequest,
    Session,
    User,
    _new_job,
    _owned_conversation,
    _begin_idempotency,
    _finish_idempotency,
    _pagination_offset,
    _pagination_result,
    _provider_config,
    _release_idempotency,
    _require_external_consent,
    current_user,
    enqueue_job,
    get_db,
    iso,
    select,
    success,
)

def create_conversation(
    payload: ConversationCreate,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    conversation = Conversation(user_id=user.id, title=payload.title.strip())
    db.add(conversation)
    db.commit()
    db.refresh(conversation)
    return success(
        {"conversation_id": conversation.id, "title": conversation.title, "created_at": iso(conversation.created_at)},
        code=201,
    )

def list_conversations(
    page_size: int = 20,
    page_token: str | None = None,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    offset = _pagination_offset(page_size, page_token)
    conversations = list(
        db.scalars(
            select(Conversation)
            .where(Conversation.user_id == user.id)
            .order_by(Conversation.created_at.desc())
            .offset(offset)
            .limit(page_size + 1)
        ).all()
    )
    data = [
        {"conversation_id": item.id, "title": item.title, "created_at": iso(item.created_at)}
        for item in conversations
    ]
    return success(_pagination_result(data, page_size, offset))

def get_conversation(conversation_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    conversation = _owned_conversation(db, conversation_id, user.id)
    return success(
        {
            "conversation_id": conversation.id,
            "title": conversation.title,
            "created_at": iso(conversation.created_at),
            "messages": [_message_view(message) for message in conversation.messages],
        }
    )

def _message_view(message: Message) -> dict[str, Any]:
    return {
        "message_id": message.id,
        "role": message.role,
        "content": message.content,
        "sources": message.sources or [],
        "created_at": iso(message.created_at),
    }

def list_messages(
    conversation_id: str,
    page_size: int = 20,
    page_token: str | None = None,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    offset = _pagination_offset(page_size, page_token)
    conversation = _owned_conversation(db, conversation_id, user.id)
    messages = db.scalars(
        select(Message)
        .where(Message.conversation_id == conversation.id)
        .order_by(Message.created_at.asc())
        .offset(offset)
        .limit(page_size + 1)
    ).all()
    data = [_message_view(message) for message in messages]
    return success(_pagination_result(data, page_size, offset))

def ask_question(
    conversation_id: str,
    payload: QuestionRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    _require_external_consent(user)
    conversation = _owned_conversation(db, conversation_id, user.id)
    message_text = payload.message.strip()
    idempotency_record, replay = _begin_idempotency(
        db,
        user.id,
        f"conversation.message:{conversation.id}",
        idempotency_key,
        {"message": message_text},
    )
    if replay is not None:
        return replay
    completed = False
    try:
        user_message = Message(
            user_id=user.id,
            conversation_id=conversation.id,
            role="user",
            content=message_text,
        )
        db.add(user_message)
        config = _provider_config(db)
        job = _new_job(
            db,
            user.id,
            "conversation_answer",
            {"conversation_id": conversation.id, "message": message_text},
        )
        enqueue_job(db, job, "app.workers.tasks.process_chat")
        response_data = {
            "conversation_id": conversation.id,
            "message_id": user_message.id,
            "job_id": job.id,
            "status": "queued",
            "provider": config["provider"],
            "model": config["model"],
        }
        _finish_idempotency(db, idempotency_record, response_data, 202)
        completed = True
        return success(response_data, code=202)
    finally:
        if not completed:
            _release_idempotency(db, idempotency_record)

router = APIRouter()
router.add_api_route("/conversations", create_conversation, methods=["POST"], status_code=201)
router.add_api_route("/conversations", list_conversations, methods=["GET"])
router.add_api_route("/conversations/{conversation_id}", get_conversation, methods=["GET"])
router.add_api_route("/conversations/{conversation_id}/messages", list_messages, methods=["GET"])
router.add_api_route("/conversations/{conversation_id}/messages", ask_question, methods=["POST"], status_code=202)
