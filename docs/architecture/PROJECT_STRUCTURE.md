# Project directory structure

The working code has been moved into the feature-oriented layout from `project.txt`, adapted to retain the root-level Vite application and the existing Python backend entrypoint.

```text
trivim-main/
├── .github/workflows/                 # Reserved for CI workflows
├── docs/
│   └── architecture/
│       └── PROJECT_STRUCTURE.md
├── src/                               # Root Vite frontend
│   ├── app/
│   │   └── App.tsx                    # Workspace composition
│   ├── components/
│   │   └── Toast.tsx
│   ├── features/
│   │   ├── auth/
│   │   │   ├── api.ts
│   │   │   └── AuthForm.tsx
│   │   ├── chat/api.ts
│   │   ├── memories/api.ts
│   │   ├── recordings/api.ts
│   │   ├── search/api.ts
│   │   └── transcripts/api.ts
│   ├── services/
│   │   ├── api.ts
│   │   └── jobs.ts
│   ├── styles/
│   │   ├── App.css
│   │   └── index.css
│   ├── types/api.ts
│   └── main.tsx
├── backend/
│   ├── app/
│   │   ├── api/v1/
│   │   │   ├── schemas.py
│   │   │   └── endpoints/
│   │   │       ├── admin.py
│   │   │       ├── auth.py
│   │   │       ├── conversations.py
│   │   │       ├── exports.py
│   │   │       ├── health.py
│   │   │       ├── jobs.py
│   │   │       ├── memories.py
│   │   │       ├── recordings.py
│   │   │       ├── routes.py            # App setup, middleware, and shared API helpers
│   │   │       └── transcripts.py
│   │   ├── core/
│   │   │   ├── config.py
│   │   │   └── security.py
│   │   ├── infrastructure/database/
│   │   │   ├── models.py
│   │   │   └── session.py
│   │   ├── modules/
│   │   │   ├── embeddings/service.py
│   │   │   ├── llm_providers/
│   │   │   │   ├── adapters/{openai,anthropic,google}.py
│   │   │   │   ├── base.py
│   │   │   │   └── orchestrator.py
│   │   │   ├── memory/service.py
│   │   │   └── transcription/service.py
│   │   ├── workers/
│   │   │   ├── celery_app.py             # Celery + Redis configuration
│   │   │   ├── handlers.py               # Audio, chat, export, and deletion job logic
│   │   │   ├── queue.py                  # Persisted-job dispatch and broker errors
│   │   │   └── tasks.py                  # Registered Celery tasks
│   │   └── main.py                    # Stable ASGI import: app.main:app
│   ├── tests/
│   │   ├── integration/test_api.py
│   │   ├── unit/test_memory_service.py
│   │   └── conftest.py
│   ├── Dockerfile
│   ├── requirements.txt
│   └── .env.example
├── database/scripts/                  # Reserved for database utilities
├── desktop-client/
│   ├── src/
│   │   ├── electron/
│   │   │   ├── main/index.ts           # Secure Electron window, protocol, permissions, session IPC
│   │   │   └── preload/index.ts        # Narrow renderer bridge
│   │   └── renderer/
│   │       ├── App.tsx                 # Sign-in, microphone capture, upload, and job status
│   │       ├── api.ts
│   │       └── styles.css
│   ├── package.json
│   └── vite.config.mts
├── tests/e2e/                          # Reserved for end-to-end UI tests
├── .env.example
├── docker-compose.yml
├── package.json
├── index.html
├── README.md
└── .gitignore
```

## What is implemented

- The frontend entry point remains `src/main.tsx`; the main workspace is in `src/app/`, shared UI in `src/components/`, and API/type logic is separated into services and feature folders.
- API requests are grouped under the matching frontend features: auth, chat, memories, recordings, search, and transcripts.
- Backend configuration/authentication, SQLAlchemy persistence, transcription, embeddings, memory extraction, LLM orchestration, and provider adapters now live in their responsibility-specific packages.
- FastAPI request handlers are implemented in resource modules under `backend/app/api/v1/endpoints/`; `endpoints/routes.py` retains app setup, middleware, and shared helpers. The stable `app.main:app` entry point is preserved.
- Celery tasks run in a separate worker process and use Redis for delivery; API-visible job status and results remain persisted in the database.
- The Electron client uses an isolated renderer, a narrow preload bridge, OS-encrypted session storage, and browser media capture for microphone audio.
- Backend integration tests and focused unit tests are organized separately.

## Reserved / not yet implemented

The following paths from the proposal are intentionally reserved, not represented by empty source files: product requirement/API/database/privacy documents; CI workflow definitions; Alembic migrations; storage adapters; dedicated recording/audio/retrieval/RAG/conversation/agent/reranking service packages; and browser end-to-end tests.

The outline's separate `frontend/` directory was adapted to root `src/` because npm and Vite are configured at the repository root. `LICENSE` was not generated because the project license must be selected by its owner.
