"""Standalone desktop entrypoint for packaging the Trivim FastAPI backend with PyInstaller."""

from __future__ import annotations

import argparse
import multiprocessing
import os
import sys
from pathlib import Path


def _configure_frozen_paths() -> None:
    if not getattr(sys, "frozen", False):
        backend_dir = str(Path(__file__).resolve().parent)
        if backend_dir not in sys.path:
            sys.path.insert(0, backend_dir)


def main() -> None:
    multiprocessing.freeze_support()
    _configure_frozen_paths()

    parser = argparse.ArgumentParser(description="Run standalone Trivim API server")
    parser.add_argument("--host", default=os.getenv("TRIVIM_HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.getenv("TRIVIM_PORT", "8000")))
    args = parser.parse_args()

    os.environ.setdefault("CELERY_TASK_ALWAYS_EAGER", "true")
    os.environ.setdefault("RATE_LIMIT_BACKEND", "memory")
    os.environ.setdefault("EMBEDDING_PROVIDER", "local")

    import uvicorn

    from app.main import app

    uvicorn.run(
        app,
        host=args.host,
        port=args.port,
        log_level="info",
        access_log=False,
    )


if __name__ == "__main__":
    main()
