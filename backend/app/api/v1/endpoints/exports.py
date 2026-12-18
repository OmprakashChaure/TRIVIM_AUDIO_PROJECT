from fastapi import APIRouter
from fastapi.responses import Response

from ....core.storage import read_decrypted_file

from .routes import (
    Depends,
    EXPORT_DIR,
    FileResponse,
    Header,
    Job,
    Session,
    User,
    _http_error,
    _begin_idempotency,
    _finish_idempotency,
    _job_view,
    _new_job,
    current_user,
    enqueue_job,
    get_db,
    _release_idempotency,
    _record_audit_event,
    select,
    success,
    timedelta,
    timezone,
    utc_now,
)

def create_export(
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    idempotency_record, replay = _begin_idempotency(
        db, user.id, "user_data_export", idempotency_key, {}
    )
    if replay is not None:
        return replay
    completed = False
    try:
        job = _new_job(db, user.id, "user_data_export", {})
        enqueue_job(db, job, "app.workers.tasks.export_data")
        response_data = {"export_id": job.id, "job_id": job.id, "status": "queued"}
        _finish_idempotency(db, idempotency_record, response_data, 202)
        completed = True
        return success(response_data, code=202)
    finally:
        if not completed:
            _release_idempotency(db, idempotency_record)

def get_export(export_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    job = db.scalar(select(Job).where(Job.id == export_id, Job.user_id == user.id, Job.job_type == "user_data_export"))
    if job is None:
        raise _http_error("RESOURCE_NOT_FOUND", "The requested export was not found.", 404)
    download_url = f"/api/v1/exports/{export_id}/download" if job.status == "completed" else None
    return success({"export_id": export_id, "status": job.status, "download_url": download_url, "error": _job_view(job)["error"]})

def download_export(export_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    job = db.scalar(select(Job).where(Job.id == export_id, Job.user_id == user.id, Job.job_type == "user_data_export"))
    if job is None or job.status != "completed":
        raise _http_error("RESOURCE_NOT_FOUND", "The completed export was not found.", 404)
    path = EXPORT_DIR / f"{export_id}.zip"
    if not path.is_file() or path.parent.resolve() != EXPORT_DIR.resolve():
        raise _http_error("RESOURCE_NOT_FOUND", "The export file is no longer available.", 404)
    created_at = job.created_at
    if created_at.tzinfo is None:
        created_at = created_at.replace(tzinfo=timezone.utc)
    if created_at < utc_now() - timedelta(days=7):
        path.unlink(missing_ok=True)
        raise _http_error("RESOURCE_NOT_FOUND", "The export has expired.", 404)
    return Response(
        content=read_decrypted_file(path),
        media_type="application/zip",
        headers={"Content-Disposition": 'attachment; filename="trivim-user-data.zip"'},
    )

def delete_user_data(
    idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    db: Session = Depends(get_db),
    user: User = Depends(current_user),
):
    idempotency_record, replay = _begin_idempotency(
        db, user.id, "user_data_deletion", idempotency_key, {}
    )
    if replay is not None:
        return replay
    completed = False
    try:
        job = _new_job(db, user.id, "user_data_deletion", {})
        enqueue_job(db, job, "app.workers.tasks.delete_user_data")
        _record_audit_event(db, user.id, "user.data_deletion_requested", "user", user.id)
        response_data = {"status": "deletion_pending", "job_id": job.id}
        _finish_idempotency(db, idempotency_record, response_data, 202)
        completed = True
        return success(response_data, code=202)
    finally:
        if not completed:
            _release_idempotency(db, idempotency_record)

router = APIRouter()
router.add_api_route("/exports", create_export, methods=["POST"], status_code=202)
router.add_api_route("/exports/{export_id}", get_export, methods=["GET"])
router.add_api_route("/exports/{export_id}/download", download_export, methods=["GET"])
router.add_api_route("/users/me/data", delete_user_data, methods=["DELETE"], status_code=202)
