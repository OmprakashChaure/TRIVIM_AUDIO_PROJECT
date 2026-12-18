# Memo — Personal Memory Assistant

An original personal-memory assistant based on the supplied SRS and API-contract documents. The interface uses familiar capture, library, and grounded-question workflows without copying TwinMind's product interface or assets.

## What works

- Responsive React workspace with Home, Ask, Memory Library, Recordings, and Settings views.
- Local demo mode with browser microphone capture, IndexedDB audio, local memories, and keyword Q&A.
- FastAPI backend with email/password registration and login, revocable bearer sessions, owner-scoped data, and explicit external-AI consent.
- Audio upload and authenticated playback; OpenAI transcription with optional diarization; structured memory extraction and embeddings.
- Memory CRUD, semantic search with keyword fallback, source-grounded LLM answers, and conversation history.
- Persisted job status for processing, export, and deletion; authenticated ZIP export and user-data deletion.
- Failed jobs can be retried by their owner up to three times. Audio retries reuse an existing transcript, and completed worker jobs safely ignore duplicate delivery.
- Versioned `/api/v1` list pagination and date filters, recording start/audio metadata, 24-hour idempotency keys for job submissions, and agent-run status/approval routes. Agent runs are read-only and do not have external tools enabled.
- Structured request-ID/error responses and process-local rate limits with `429`/`Retry-After` responses.
- PostgreSQL/pgvector configuration and a SQLite development default.
- Electron desktop client for microphone capture, encrypted sign-in storage, and recording upload/processing.
- Celery worker tasks dispatched through Redis; Docker Compose runs the API, worker, PostgreSQL, and Redis together.

## Run the frontend demo

Requirements: Node.js 20.19+.

```powershell
npm install
npm run dev
```

Open the local URL printed by Vite. The microphone feature requires a secure context (localhost is supported) and permission from the user. Demo data remains in this browser.

## Run the backend locally

Requirements: Python 3.11+.

```powershell
Set-Location backend
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `backend/.env` to add provider keys. By default, the backend uses SQLite and stores its database, uploaded audio, and exports under the project `data` directory. SQLite works without provider keys for authentication, memory CRUD, keyword search, export, and deletion. Set `OPENAI_API_KEY` for transcription and embeddings and configure an LLM provider key for memory extraction and answers.

Run the API from the `backend` directory:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --env-file .env
```

Then run the frontend in another terminal. It connects to `http://localhost:8000/api/v1` by default; override this with `VITE_API_BASE_URL` when needed. Sign in or create an account from **Settings** to switch from local demo data to backend data.

Background jobs require Redis and a Celery worker. For a local SQLite API, start Redis with `docker compose up -d redis`, then start a worker from the `backend` directory in another terminal:

```powershell
.\.venv\Scripts\celery.exe -A app.workers.celery_app:celery_app worker --loglevel=INFO --pool=solo
```

Start Celery Beat in another terminal as well; it schedules daily removal of raw audio older than 30 days:

```powershell
.\.venv\Scripts\celery.exe -A app.workers.celery_app:celery_app beat --loglevel=INFO
```

The worker, scheduler, and API must use the same `DATABASE_URL`, `CELERY_BROKER_URL`, and `APP_DATA_DIR`. Without Redis, jobs and scheduled audio retention do not run; job-creating API requests return a clear `503` response.

## Run the desktop client

The desktop app uses Electron, React, and TypeScript. Start the API and worker as above, then:

```powershell
Set-Location desktop-client
npm install
npm run dev
```

The client signs in to the backend, requests microphone permission, and keeps each recording local until you upload it. The access token is stored using Electron's OS-backed `safeStorage`; external AI processing requires the user's explicit consent. Create a Windows installer with `npm run package`.

The desktop client defaults to `http://127.0.0.1:8000/api/v1`. Set `VITE_API_BASE_URL` in the build environment to target a hosted API before packaging.

The first account matching `BOOTSTRAP_ADMIN_EMAIL` is an administrator. Admins can choose a configured LLM provider/model in Settings; provider credentials must be set as backend environment variables and are never sent to the browser.

## PostgreSQL + pgvector

Docker Compose starts PostgreSQL with pgvector, Redis, the API, and a separate Celery worker:

```powershell
Copy-Item .env.example .env
```

Edit the root `.env`: set a long URL-safe `POSTGRES_PASSWORD`, a distinct random `JWT_SECRET` of at least 32 characters, and any provider credentials. Then run:

```powershell
docker compose up --build
```

The API is available at `http://localhost:8000`; run the web frontend with `npm run dev` or the desktop client with `Set-Location desktop-client; npm run dev`. The PostgreSQL extension and vector index are initialized on API startup. API and worker share the same persistent application-data volume for uploaded audio and export files.

## Privacy and implementation limits

- Personal content is not sent to external AI providers until the signed-in user enables **External AI processing** in Settings. Disabling consent before a queued job executes prevents its next external-processing stage.
- The transcription path locally decodes audio, applies high-pass and FFmpeg noise reduction, resamples to mono 16 kHz, and uses WebRTC VAD while preserving the original timeline. Raw audio is scheduled for deletion after 30 days; transcripts and memories are retained until user deletion.
- Transcription auto-detects languages supported by the configured ASR provider. Embeddings remain `text-embedding-3-small` at 1536 dimensions to match the current PostgreSQL vector schema.
- Provider keys stay on the backend. `OPENAI_API_KEY` is currently used for ASR and embeddings; OpenAI, Anthropic, or Google can be selected for LLM generation.
- The default embedding choice is `text-embedding-3-small` (1536 dimensions), an MVP implementation choice rather than the SRS's proposed Qwen embedding model.
- Jobs are persisted in the database and dispatched to Celery through Redis. Worker tasks acknowledge after execution and are configured for redelivery if a worker process is lost. User-triggered retries are bounded, but dead-letter handling and production monitoring still need operational design.
- SRS decisions still needed before claiming full production compliance: approved audio-retention period and supported-language set; whether to add local VAD, noise reduction, or resampling; approval of the embedding model; provider usage/cost reporting; full-account deletion semantics; and an approved MCP/tool allowlist. Agent runs remain read-only until tools are explicitly approved.
- Database tables are created at startup for this MVP; versioned schema migrations are not configured. Startup includes a compatibility upgrade for the recording metadata columns. PostgreSQL/pgvector deployment should be validated in the target environment before production use.
- Production still requires HTTPS, managed secrets, encrypted database and server-side file storage, backups, a distributed rate limiter, retention controls, and monitoring. The current rate limiter is process-local and resets on restart; local file storage is not encrypted by the app.
- The HLD, LLD, and database attachments supplied for planning do not specify all deployment, migration, and provider details, so the defaults above are explicit implementation choices.

## Tests and checks

```powershell
Set-Location backend
.\.venv\Scripts\python.exe -m pytest -q
Set-Location ..
npm run build
npm run lint
Set-Location desktop-client
npm run build
npm run lint
```
