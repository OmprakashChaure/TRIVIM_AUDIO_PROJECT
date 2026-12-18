from fastapi import APIRouter, HTTPException

from .routes import (
    Depends,
    Job,
    Session,
    User,
    _record_audit_event,
    _http_error,
    _job_view,
    current_user,
    enqueue_job,
    get_db,
    select,
    success,
)

RETRYABLE_TASKS = {
    "audio_processing": "app.workers.tasks.process_audio",
    "conversation_answer": "app.workers.tasks.process_chat",
    "agent_run": "app.workers.tasks.process_agent_run",
    "memory_deletion": "app.workers.tasks.delete_memory",
    "memory_reindex": "app.workers.tasks.reindex_memory",
    "user_data_export": "app.workers.tasks.export_data",
    "user_data_deletion": "app.workers.tasks.delete_user_data",
}


def get_job(job_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    job = db.scalar(select(Job).where(Job.id == job_id, Job.user_id == user.id))
    if job is None:
        raise _http_error("RESOURCE_NOT_FOUND", "The requested job was not found.", 404)
    return success(_job_view(job))


def retry_job(job_id: str, db: Session = Depends(get_db), user: User = Depends(current_user)):
    job = db.scalar(select(Job).where(Job.id == job_id, Job.user_id == user.id))
    if job is None:
        raise _http_error("RESOURCE_NOT_FOUND", "The requested job was not found.", 404)
    if job.status != "failed":
        raise _http_error("JOB_NOT_RETRYABLE", "Only failed jobs can be retried.", 409)
    if job.retry_count >= 3:
        raise _http_error("JOB_RETRY_LIMIT_REACHED", "This job has reached its retry limit.", 409)
    task_name = RETRYABLE_TASKS.get(job.job_type)
    if task_name is None:
        raise _http_error("JOB_NOT_RETRYABLE", "This job type cannot be retried.", 409)

    previous_retry_count = job.retry_count
    job.status = "queued"
    job.progress = 0
    job.error_code = None
    job.error_message = None
    job.completed_at = None
    job.result = None
    job.retry_count += 1
    db.commit()
    try:
        enqueue_job(db, job, task_name)
    except HTTPException:
        job.retry_count = previous_retry_count
        db.commit()
        raise
    _record_audit_event(
        db,
        user.id,
        "job.retry_requested",
        "job",
        job.id,
        {"job_type": job.job_type, "retry_count": job.retry_count},
    )
    return success(_job_view(job), code=202)


router = APIRouter()
router.add_api_route("/jobs/{job_id}", get_job, methods=["GET"])
router.add_api_route("/jobs/{job_id}/retry", retry_job, methods=["POST"], status_code=202)
