from fastapi import APIRouter

from ....modules.agents.mcp_client import discover_mcp_tools, load_approved_mcp_servers, redact_mcp_servers
from ....modules.usage.service import summarize_usage
from ..schemas import MCPServersUpdate, MCPServerTestRequest
from .routes import (
    AuditEvent,
    Depends,
    Job,
    ProviderConfigUpdate,
    Session,
    SystemSetting,
    User,
    _admin_user,
    _credential_configured,
    _http_error,
    _job_view,
    _pagination_offset,
    _pagination_result,
    _provider_config,
    _record_audit_event,
    enqueue_job,
    iso,
    get_db,
    select,
    success,
)
from .jobs import RETRYABLE_TASKS

def get_provider_config(db: Session = Depends(get_db), _admin: User = Depends(_admin_user)):
    selected = _provider_config(db)
    providers = []
    for provider in ("groq", "openai", "anthropic", "google"):
        providers.append(
            {
                "provider": provider,
                "selected": provider == selected["provider"],
                "enabled": provider == selected["provider"] and selected.get("enabled", True),
                "configured": _credential_configured(provider),
                "selected_model": selected["model"] if provider == selected["provider"] else None,
            }
        )
    return success(providers)

def update_provider_config(
    payload: ProviderConfigUpdate,
    db: Session = Depends(get_db),
    _admin: User = Depends(_admin_user),
):
    provider = payload.provider
    model = payload.model
    enabled = payload.enabled
    if provider not in {"openai", "anthropic", "google", "groq"}:
        raise _http_error("REQUEST_VALIDATION_FAILED", "provider, model, and enabled are required and must be valid.", 422)
    if enabled and not _credential_configured(provider):
        raise _http_error("LLM_PROVIDER_AUTH_FAILED", "The provider has no backend credential configured.", 409)
    setting = db.get(SystemSetting, "llm")
    value = {"provider": provider, "model": model.strip(), "enabled": enabled}
    if setting is None:
        db.add(SystemSetting(key="llm", value=value))
    else:
        setting.value = value
    db.commit()
    _record_audit_event(db, _admin.id, "provider.configured", "llm_provider", provider)
    return success(value)

def list_audit_events(
    page_size: int = 50,
    page_token: str | None = None,
    event_type: str | None = None,
    db: Session = Depends(get_db),
    _admin: User = Depends(_admin_user),
):
    offset = _pagination_offset(page_size, page_token)
    query = select(AuditEvent)
    if event_type:
        query = query.where(AuditEvent.event_type == event_type)
    events = list(
        db.scalars(
            query.order_by(AuditEvent.created_at.desc())
            .offset(offset)
            .limit(page_size + 1)
        ).all()
    )
    return success(
        _pagination_result(
            [
                {
                    "event_id": event.id,
                    "user_id": event.user_id,
                    "event_type": event.event_type,
                    "resource_type": event.resource_type,
                    "resource_id": event.resource_id,
                    "details": event.details or {},
                    "created_at": iso(event.created_at),
                }
                for event in events
            ],
            page_size,
            offset,
        )
    )


def get_usage_report(days: int = 30, db: Session = Depends(get_db), _admin: User = Depends(_admin_user)):
    return success(summarize_usage(db, user_id=None, days=min(max(days, 1), 365)))


def list_mcp_servers(db: Session = Depends(get_db), _admin: User = Depends(_admin_user)):
    return success({"servers": redact_mcp_servers(load_approved_mcp_servers(db))})


def update_mcp_servers(
    payload: MCPServersUpdate,
    db: Session = Depends(get_db),
    _admin: User = Depends(_admin_user),
):
    cleaned = []
    for server in payload.servers:
        url = server.url.strip()
        if not url.startswith(("https://", "http://127.0.0.1", "http://localhost")):
            raise _http_error(
                "REQUEST_VALIDATION_FAILED",
                "MCP server URL must start with https://, http://127.0.0.1, or http://localhost.",
                422,
            )
        cleaned.append(
            {
                "name": server.name.strip(),
                "url": url,
                "allowed_tools": [t.strip() for t in server.allowed_tools if t.strip()],
                "sensitive": server.sensitive,
                "headers": server.headers,
            }
        )
    setting = db.get(SystemSetting, "mcp_servers")
    value = {"servers": cleaned}
    if setting is None:
        db.add(SystemSetting(key="mcp_servers", value=value))
    else:
        setting.value = value
    db.commit()
    _record_audit_event(db, _admin.id, "mcp.servers_updated", "system_setting", "mcp_servers", {"count": len(cleaned)})
    return success({"servers": redact_mcp_servers(load_approved_mcp_servers(db))})


def test_mcp_server(payload: MCPServerTestRequest, _admin: User = Depends(_admin_user)):
    tools = discover_mcp_tools(payload.url.strip(), headers=payload.headers)
    return success({"url": payload.url.strip(), "reachable": True, "tools": tools})


def list_failed_jobs(
    page_size: int = 20,
    page_token: str | None = None,
    db: Session = Depends(get_db),
    _admin: User = Depends(_admin_user),
):
    offset = _pagination_offset(page_size, page_token)
    jobs = list(
        db.scalars(
            select(Job)
            .where(Job.status == "failed")
            .order_by(Job.created_at.desc())
            .offset(offset)
            .limit(page_size + 1)
        ).all()
    )
    return success(_pagination_result([_job_view(job) for job in jobs], page_size, offset))


def requeue_dead_letter_job(
    job_id: str,
    db: Session = Depends(get_db),
    _admin: User = Depends(_admin_user),
):
    job = db.get(Job, job_id)
    if job is None:
        raise _http_error("RESOURCE_NOT_FOUND", "The requested job was not found.", 404)
    if job.status != "failed":
        raise _http_error("JOB_NOT_RETRYABLE", "Only failed jobs can be requeued.", 409)
    task_name = RETRYABLE_TASKS.get(job.job_type)
    if task_name is None:
        raise _http_error("JOB_NOT_RETRYABLE", "This job type cannot be requeued.", 409)
    job.status = "queued"
    job.progress = 0
    job.error_code = None
    job.error_message = None
    job.completed_at = None
    job.result = None
    job.retry_count = 0
    db.commit()
    enqueue_job(db, job, task_name)
    db.refresh(job)
    _record_audit_event(db, _admin.id, "admin.job_requeued", "job", job.id, {"job_type": job.job_type})
    return success(_job_view(job), code=202)


router = APIRouter()
router.add_api_route("/admin/llm/providers", get_provider_config, methods=["GET"])
router.add_api_route("/admin/llm/config", update_provider_config, methods=["PATCH"])
router.add_api_route("/admin/audit/events", list_audit_events, methods=["GET"])
router.add_api_route("/admin/usage", get_usage_report, methods=["GET"])
router.add_api_route("/admin/mcp/servers", list_mcp_servers, methods=["GET"])
router.add_api_route("/admin/mcp/servers", update_mcp_servers, methods=["PUT"])
router.add_api_route("/admin/mcp/servers/test", test_mcp_server, methods=["POST"])
router.add_api_route("/admin/jobs/failed", list_failed_jobs, methods=["GET"])
router.add_api_route("/admin/jobs/{job_id}/requeue", requeue_dead_letter_job, methods=["POST"], status_code=202)
