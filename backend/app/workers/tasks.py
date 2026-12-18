import logging
from collections.abc import Callable

from sqlalchemy.exc import SQLAlchemyError

from .celery_app import celery_app
from ..infrastructure.database.models import Job, utc_now
from ..infrastructure.database.session import SessionLocal

logger = logging.getLogger(__name__)


def execute_job(job_id: str, handler: Callable[[str], None]) -> None:
    try:
        handler(job_id)
    except Exception:
        logger.exception("Unhandled failure while executing background job %s.", job_id)
        db = SessionLocal()
        try:
            job = db.get(Job, job_id)
            if job and job.status in {"queued", "running"}:
                job.status = "failed"
                job.error_code = "JOB_EXECUTION_FAILED"
                job.error_message = "The background worker could not complete this operation."
                job.completed_at = utc_now()
                db.commit()
        except SQLAlchemyError:
            db.rollback()
            logger.exception("Could not persist failure state for background job %s.", job_id)
        finally:
            db.close()
        raise


@celery_app.task(name="app.workers.tasks.process_audio", acks_late=True)
def process_audio(job_id: str) -> None:
    from .handlers import _audio_processing_job

    execute_job(job_id, _audio_processing_job)


@celery_app.task(name="app.workers.tasks.process_chat", acks_late=True)
def process_chat(job_id: str) -> None:
    from .handlers import _chat_processing_job

    execute_job(job_id, _chat_processing_job)


@celery_app.task(name="app.workers.tasks.process_agent_run", acks_late=True)
def process_agent_run(job_id: str) -> None:
    from .handlers import _agent_run_job

    execute_job(job_id, _agent_run_job)


@celery_app.task(name="app.workers.tasks.delete_memory", acks_late=True)
def delete_memory(job_id: str) -> None:
    from .handlers import _delete_memory_job

    execute_job(job_id, _delete_memory_job)


@celery_app.task(name="app.workers.tasks.reindex_memory", acks_late=True)
def reindex_memory(job_id: str) -> None:
    from .handlers import _reindex_memory_job

    execute_job(job_id, _reindex_memory_job)


@celery_app.task(name="app.workers.tasks.export_data", acks_late=True)
def export_data(job_id: str) -> None:
    from .handlers import _export_job

    execute_job(job_id, _export_job)


@celery_app.task(name="app.workers.tasks.delete_user_data", acks_late=True)
def delete_user_data(job_id: str) -> None:
    from .handlers import _delete_user_data_job

    execute_job(job_id, _delete_user_data_job)


@celery_app.task(name="app.workers.tasks.cleanup_expired_audio", acks_late=True)
def cleanup_expired_audio() -> int:
    from .handlers import _cleanup_expired_audio

    return _cleanup_expired_audio()
