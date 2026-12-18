from fastapi import APIRouter

from ....core.rate_limit import redis_rate_limit_active
from ....core.storage import storage_encryption_active
from ....modules.embeddings.service import active_embedding_model_name, active_embedding_provider
from .routes import (
    Depends,
    OPENAI_API_KEY,
    Session,
    get_db,
    select,
)

def live():
    return {"status": "alive"}

def ready(db: Session = Depends(get_db)):
    db.execute(select(1))
    return {
        "status": "ready",
        "database": "ok",
        "rate_limit_backend": "redis" if redis_rate_limit_active() else "memory",
        "storage_encryption": storage_encryption_active(),
        "embedding_provider": active_embedding_provider(OPENAI_API_KEY),
        "embedding_model": active_embedding_model_name(OPENAI_API_KEY),
    }

router = APIRouter()
router.add_api_route("/health/live", live, methods=["GET"])
router.add_api_route("/health/ready", ready, methods=["GET"])
