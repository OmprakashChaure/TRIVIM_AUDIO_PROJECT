import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env", override=False)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = Path(os.getenv("APP_DATA_DIR", PROJECT_ROOT / "data")).resolve()
UPLOAD_DIR = DATA_DIR / "audio"
EXPORT_DIR = DATA_DIR / "exports"
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{(DATA_DIR / 'memo.db').as_posix()}")
JWT_SECRET = os.getenv("JWT_SECRET", "")
APP_ENV = os.getenv("APP_ENV", "development")
ACCESS_TOKEN_MINUTES = int(os.getenv("ACCESS_TOKEN_MINUTES", "525600"))
MAX_AUDIO_BYTES = int(os.getenv("MAX_AUDIO_BYTES", str(100 * 1024 * 1024)))
AUDIO_RETENTION_DAYS = 30
if ACCESS_TOKEN_MINUTES < 1:
    raise ValueError("ACCESS_TOKEN_MINUTES must be positive.")
if MAX_AUDIO_BYTES < 1:
    raise ValueError("MAX_AUDIO_BYTES must be positive.")
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
ASR_PROVIDER = os.getenv("ASR_PROVIDER", "auto").lower()
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY", "")
DEEPGRAM_MODEL = os.getenv("DEEPGRAM_MODEL", "nova-3")
DEEPGRAM_LANGUAGE = os.getenv("DEEPGRAM_LANGUAGE", "multi")
DEEPGRAM_SMART_FORMAT = os.getenv("DEEPGRAM_SMART_FORMAT", "true").lower() in {"1", "true", "yes"}
EMBEDDING_PROVIDER = os.getenv("EMBEDDING_PROVIDER", "auto").lower()
LOCAL_EMBEDDING_MODEL = os.getenv(
    "LOCAL_EMBEDDING_MODEL",
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
)
HUGGINGFACE_API_KEY = os.getenv("HUGGINGFACE_API_KEY", "")
HUGGINGFACE_EMBEDDING_MODEL = os.getenv("HUGGINGFACE_EMBEDDING_MODEL", "Qwen/Qwen3-Embedding-0.6B")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_TRANSCRIPTION_MODEL = os.getenv("OPENAI_TRANSCRIPTION_MODEL", "whisper-1")
OPENAI_DIARIZATION_MODEL = os.getenv("OPENAI_DIARIZATION_MODEL", "gpt-4o-transcribe-diarize")
OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS", "1536"))
if EMBEDDING_DIMENSIONS < 64 or EMBEDDING_DIMENSIONS > 4096:
    raise ValueError("EMBEDDING_DIMENSIONS must be between 64 and 4096.")
RERANKER_ENABLED = os.getenv("RERANKER_ENABLED", "true").lower() in {"1", "true", "yes"}
MCP_SERVERS_JSON = os.getenv("MCP_SERVERS_JSON", "")
ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
ANTHROPIC_API_VERSION = os.getenv("ANTHROPIC_API_VERSION", "2023-06-01")
GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY", "")
ALLOWED_ORIGINS = [
    origin.strip()
    for origin in os.getenv(
        "ALLOWED_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:5174,http://127.0.0.1:5174",
    ).split(",")
    if origin.strip()
]
BOOTSTRAP_ADMIN_EMAIL = os.getenv("BOOTSTRAP_ADMIN_EMAIL", "").strip().lower()
CELERY_BROKER_URL = os.getenv("CELERY_BROKER_URL", "redis://localhost:6379/0")
CELERY_TASK_ALWAYS_EAGER = os.getenv("CELERY_TASK_ALWAYS_EAGER", "false").lower() in {"1", "true", "yes"}
RATE_LIMIT_BACKEND = os.getenv("RATE_LIMIT_BACKEND", "auto").lower()
RATE_LIMIT_REDIS_URL = os.getenv("RATE_LIMIT_REDIS_URL", CELERY_BROKER_URL)
STORAGE_ENCRYPTION_KEY = os.getenv("STORAGE_ENCRYPTION_KEY", "")
STORAGE_ENCRYPTION_ENABLED = os.getenv(
    "STORAGE_ENCRYPTION_ENABLED",
    "true" if (STORAGE_ENCRYPTION_KEY or APP_ENV != "development") else "false",
).lower() in {"1", "true", "yes"}
MAX_NOTE_BYTES = int(os.getenv("MAX_NOTE_BYTES", str(2 * 1024 * 1024)))
ALLOWED_ORIGINS = list(dict.fromkeys([*ALLOWED_ORIGINS, "memo://app"]))

