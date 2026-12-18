import logging

from fastapi import HTTPException
from kombu.exceptions import OperationalError
from sqlalchemy.orm import Session

from ..infrastructure.database.models import Job, utc_now
from .celery_app import celery_app

logger = logging.getLogger(__name__)


def enqueue_job(db: Session, job: Job, task_name: str) -> None:
    try:
        from . import tasks as _registered_tasks

        task = celery_app.tasks[task_name]
        task.apply_async(args=[job.id])
    except OperationalError as error:
        logger.error("Could not enqueue %s job %s because the broker is unavailable.", job.job_type, job.id)
        job.status = "failed"
        job.error_code = "JOB_QUEUE_UNAVAILABLE"
        job.error_message = "The background job broker is unavailable; retry the operation later."
        job.completed_at = utc_now()
        db.commit()
        raise HTTPException(
            status_code=503,
            detail={
                "code": "JOB_QUEUE_UNAVAILABLE",
                "message": "The background job broker is unavailable; retry the operation later.",
            },
        ) from error
