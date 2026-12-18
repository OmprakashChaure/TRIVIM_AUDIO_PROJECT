import os
import tempfile
from pathlib import Path

test_data = Path(tempfile.gettempdir()) / f"memo-backend-tests-{os.getpid()}"
test_data.mkdir(parents=True, exist_ok=True)
os.environ["DATABASE_URL"] = f"sqlite:///{(test_data / 'memo.db').as_posix()}"
os.environ["APP_DATA_DIR"] = str(test_data)
os.environ["APP_ENV"] = "development"
os.environ["DEEPGRAM_API_KEY"] = ""
os.environ["GROQ_API_KEY"] = ""
os.environ["EMBEDDING_PROVIDER"] = "openai"
os.environ["OPENAI_API_KEY"] = ""
os.environ["ANTHROPIC_API_KEY"] = ""
os.environ["GOOGLE_API_KEY"] = ""
os.environ["CELERY_TASK_ALWAYS_EAGER"] = "1"
