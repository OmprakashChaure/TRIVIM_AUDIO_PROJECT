from fastapi import APIRouter, Header

from ....modules.agents.orchestrator import resume_agent_after_approval
from ....modules.agents.tools import available_tools_catalog
from .routes import (
    AgentApprovalRequest,
    AgentRunRequest,
    Conversation,
    Depends,
    Job,
    Message,
    Session,
    User,
    _begin_idempotency,
    _complete_job,
    _finish_idempotency,
    _http_error,
    _new_job,
    _owned_conversation,
    _release_idempotency,
    _require_external_consent,
    current_user,
    enqueue_job,
    get_db,
    select,
    success,
)


def create_agent_run(
    payload: AgentRunRequest,
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    _require_external_consent(user)
    task = payload.task.strip()
    idempotency_record, replay = _begin_idempotency(
        db,
        user.id,
        "agent.run",
        idempotency_key,
        {"task": task, "conversation_id": payload.conversation_id},
    )
    if replay is not None:
        return replay
    completed = False
    try:
        if payload.conversation_id:
            conversation = _owned_conversation(db, payload.conversation_id, user.id)
        else:
            conversation = Conversation(user_id=user.id, title=task[:250])
            db.add(conversation)
            db.flush()
        user_message = Message(
            user_id=user.id,
            conversation_id=conversation.id,
            role="user",
            content=task,
        )
        db.add(user_message)
        job = _new_job(
            db,
            user.id,
            "agent_run",
            {
                "conversation_id": conversation.id,
                "message": task,
                "agent_task": task,
                "execution_mode": "controlled_tools",
                "tools_used": [],
            },
        )
        enqueue_job(db, job, "app.workers.tasks.process_agent_run")
        response_data = {
            "agent_run_id": job.id,
            "job_id": job.id,
            "conversation_id": conversation.id,
            "status": "queued",
        }
        _finish_idempotency(db, idempotency_record, response_data, 202)
        completed = True
        return success(response_data, code=202)
    finally:
        if not completed:
            _release_idempotency(db, idempotency_record)


def get_agent_run(
    agent_run_id: str,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    job = db.scalar(
        select(Job).where(
            Job.id == agent_run_id,
            Job.user_id == user.id,
            Job.job_type == "agent_run",
        )
    )
    if job is None:
        raise _http_error("RESOURCE_NOT_FOUND", "The requested agent run was not found.", 404)
    result = job.result or {}
    return success(
        {
            "agent_run_id": job.id,
            "conversation_id": job.request_data.get("conversation_id"),
            "status": job.status,
            "result": result.get("content") if job.status == "completed" else None,
            "tools_used": result.get("tools_used", []),
            "approval_status": job.request_data.get("approval_status"),
            "pending_action": result.get("pending_action") or job.request_data.get("pending_action"),
            "error": (
                {"code": job.error_code, "message": job.error_message}
                if job.error_code
                else None
            ),
        }
    )


def approve_agent_run(
    agent_run_id: str,
    payload: AgentApprovalRequest,
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    job = db.scalar(
        select(Job).where(
            Job.id == agent_run_id,
            Job.user_id == user.id,
            Job.job_type == "agent_run",
        )
    )
    if job is None:
        raise _http_error("RESOURCE_NOT_FOUND", "The requested agent run was not found.", 404)
    if job.request_data.get("approval_status") != "pending":
        raise _http_error("NO_PENDING_APPROVAL", "This agent run has no sensitive action awaiting approval.", 409)
    job.request_data = {
        **job.request_data,
        "approval_status": "approved" if payload.decision == "approve" else "rejected",
    }
    db.commit()
    outcome = resume_agent_after_approval(db, user, job, payload.decision)
    _complete_job(db, job, outcome)
    return success(
        {
            "agent_run_id": job.id,
            "approval_status": job.request_data["approval_status"],
            "status": job.status,
            "result": outcome["content"],
            "tools_used": outcome["tools_used"],
            "conversation_id": outcome["conversation_id"],
        }
    )


def list_agent_tools(db: Session = Depends(get_db), user: User = Depends(current_user)):
    return success({"tools": available_tools_catalog(db)})


router = APIRouter()
router.add_api_route("/agent/tools", list_agent_tools, methods=["GET"])
router.add_api_route("/agent/runs", create_agent_run, methods=["POST"], status_code=202)
router.add_api_route("/agent/runs/{agent_run_id}", get_agent_run, methods=["GET"])
router.add_api_route(
    "/agent/runs/{agent_run_id}/approval",
    approve_agent_run,
    methods=["POST"],
)
