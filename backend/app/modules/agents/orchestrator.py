import json
from typing import Any

from sqlalchemy.orm import Session

from ...infrastructure.database.models import AuditEvent, Job, Message, User
from ..llm_providers.base import ProviderFailure, strip_json_fences
from ..llm_providers.orchestrator import generate_text
from .tools import available_tools_catalog, execute_validated_tool, validate_tool_call


def _record_audit(db: Session, user_id: str, event_type: str, resource_id: str, details: dict[str, Any]) -> None:
    db.add(
        AuditEvent(
            user_id=user_id,
            event_type=event_type,
            resource_type="agent_run",
            resource_id=resource_id,
            details=details,
        )
    )
    db.commit()


def run_agent_workflow(
    db: Session,
    user: User,
    job: Job,
    provider: str,
    model: str,
) -> dict[str, Any]:
    """Execute a multi-step agent run with schema validation and sensitive-action approval."""
    task = str(job.request_data.get("agent_task") or job.request_data.get("message") or "").strip()
    conversation_id = job.request_data["conversation_id"]
    catalog = available_tools_catalog(db)
    operations_summary = [
        {
            "name": item["name"],
            "description": item["description"],
            "requires_approval": item["sensitive"],
            "fields": list((item.get("parameters") or {}).get("properties", {}).keys()),
        }
        for item in catalog
    ]
    tools_used: list[dict[str, Any]] = []
    observations: list[dict[str, Any]] = []

    system = (
        "You are Trivim's controlled Personal AI Assistant. Plan steps using the allowlisted operations below to inspect saved records "
        "or propose a state-changing operation (such as create_memory or delete_memory). "
        "Output ONLY a single JSON object (no markdown fences) matching one of two formats:\n"
        '1) {"kind": "step", "name": "<operation_name>", "params": {...}, "reason": "<short reason>"}\n'
        '2) {"kind": "reply", "answer": "<concise grounded answer>"}\n'
        f"Allowlisted operations:\n{json.dumps(operations_summary, ensure_ascii=False)}"
    )

    for _step in range(4):
        prompt = json.dumps({"task": task, "previous_results": observations}, ensure_ascii=False)
        raw = generate_text([{"role": "user", "content": prompt}], system=system, provider=provider, model=model)
        try:
            decision = json.loads(strip_json_fences(raw))
        except json.JSONDecodeError as error:
            raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The agent model did not return valid JSON.") from error
        if not isinstance(decision, dict):
            raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The agent response must be a JSON object.")

        action = decision.get("action") or decision.get("kind")
        if action in {"final", "reply"}:
            answer = str(decision.get("answer") or decision.get("reply") or "").strip()
            if not answer:
                raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The agent returned an empty final answer.")
            assistant = Message(
                user_id=user.id,
                conversation_id=conversation_id,
                role="assistant",
                content=answer,
                sources=[],
            )
            db.add(assistant)
            db.commit()
            db.refresh(assistant)
            return {
                "status": "completed",
                "conversation_id": conversation_id,
                "message_id": assistant.id,
                "content": answer,
                "tools_used": tools_used,
                "provider": provider,
                "model": model,
            }

        if action not in {"tool_call", "step"}:
            raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The agent returned an unsupported action type.")

        tool_name = str(decision.get("tool") or decision.get("name") or "").strip()
        raw_args = decision["arguments"] if "arguments" in decision else decision.get("params", {})
        validated_args, is_sensitive = validate_tool_call(tool_name, raw_args, db=db)
        reason = str(decision.get("reason") or "")[:240]

        if is_sensitive:
            pending_action = {"tool": tool_name, "arguments": validated_args, "reason": reason}
            job.request_data = {
                **job.request_data,
                "approval_status": "pending",
                "pending_action": pending_action,
            }
            job.status = "awaiting_approval"
            job.progress = 0.7
            job.result = {
                "conversation_id": conversation_id,
                "tools_used": tools_used,
                "pending_action": pending_action,
            }
            db.commit()
            _record_audit(db, user.id, "agent.approval_requested", job.id, {"tool": tool_name})
            return {
                "status": "awaiting_approval",
                "conversation_id": conversation_id,
                "tools_used": tools_used,
                "pending_action": pending_action,
            }

        output = execute_validated_tool(db, user, tool_name, validated_args)
        entry = {"tool": tool_name, "arguments": validated_args, "sensitive": False, "status": "completed"}
        tools_used.append(entry)
        observations.append({"tool": tool_name, "output": output})
        _record_audit(db, user.id, "agent.tool_executed", job.id, {"tool": tool_name})

    fallback_answer = "I reviewed your saved records using the available tools, but could not finalize a response within the step limit."
    if observations:
        fallback_answer = f"Completed tool lookup ({', '.join(t['tool'] for t in tools_used)}). Results:\n{json.dumps(observations[-1]['output'], ensure_ascii=False)[:1000]}"
    assistant = Message(
        user_id=user.id,
        conversation_id=conversation_id,
        role="assistant",
        content=fallback_answer,
        sources=[],
    )
    db.add(assistant)
    db.commit()
    db.refresh(assistant)
    return {
        "status": "completed",
        "conversation_id": conversation_id,
        "message_id": assistant.id,
        "content": fallback_answer,
        "tools_used": tools_used,
        "provider": provider,
        "model": model,
    }


def resume_agent_after_approval(
    db: Session,
    user: User,
    job: Job,
    decision: str,
) -> dict[str, Any]:
    """Execute or reject a paused sensitive tool action after user confirmation."""
    pending = job.request_data.get("pending_action") or {}
    tool_name = str(pending.get("tool") or "")
    raw_args = pending.get("arguments") or {}
    conversation_id = job.request_data["conversation_id"]
    prior_result = dict(job.result or {})
    tools_used = list(prior_result.get("tools_used") or [])

    if decision == "approve":
        validated_args, _ = validate_tool_call(tool_name, raw_args, db=db)
        output = execute_validated_tool(db, user, tool_name, validated_args)
        tools_used.append({"tool": tool_name, "arguments": validated_args, "sensitive": True, "status": "approved"})
        content = f"Approved and executed `{tool_name}` successfully.\nDetails: {json.dumps(output, ensure_ascii=False)}"
        _record_audit(db, user.id, "agent.tool_approved", job.id, {"tool": tool_name})
    else:
        tools_used.append({"tool": tool_name, "arguments": raw_args, "sensitive": True, "status": "rejected"})
        content = f"Cancelled `{tool_name}` as requested. No changes were made."
        _record_audit(db, user.id, "agent.tool_rejected", job.id, {"tool": tool_name})

    assistant = Message(
        user_id=user.id,
        conversation_id=conversation_id,
        role="assistant",
        content=content,
        sources=[],
    )
    db.add(assistant)
    db.commit()
    db.refresh(assistant)
    return {
        "conversation_id": conversation_id,
        "message_id": assistant.id,
        "content": content,
        "tools_used": tools_used,
        "approval_status": "approved" if decision == "approve" else "rejected",
    }
