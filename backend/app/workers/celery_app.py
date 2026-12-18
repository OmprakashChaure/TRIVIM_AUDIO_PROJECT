from datetime import timedelta
from pathlib import Path

from celery import Celery
from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

from ..core.config import CELERY_BROKER_URL, CELERY_TASK_ALWAYS_EAGER

celery_app = Celery(
    "memo",
    broker=CELERY_BROKER_URL,
    include=["app.workers.tasks"],
)
celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
    task_track_started=True,
    task_always_eager=CELERY_TASK_ALWAYS_EAGER,
    task_eager_propagates=CELERY_TASK_ALWAYS_EAGER,
    broker_connection_retry_on_startup=True,
    beat_schedule={
        "purge-expired-audio-daily": {
            "task": "app.workers.tasks.cleanup_expired_audio",
            "schedule": timedelta(days=1),
        },
    },
)
