# API-AIML-001 Contract Summary

All routes are served under `/api/v1` with `{ "data": ..., "meta": ... }` envelopes on success and `{ "error": { "code", "message" } }` on errors.

## Authentication & Privacy
- `POST /auth/register`, `POST /auth/login`, `POST /auth/logout`
- `PATCH /users/me/consent` (`external_processing_consent`)
- `POST /users/me/export`, `DELETE /users/me/data`

## Recordings & 1-to-1 Transcripts
- `POST /recordings`, `GET /recordings`, `GET /recordings/{recording_id}`, `DELETE /recordings/{recording_id}`
- `PUT /recordings/{recording_id}/audio`, `POST /recordings/{recording_id}/process`
- `GET /recordings/{recording_id}/transcript` -> strictly 1-to-1 per `recording_id` (`unique=True`)

## Memories & Hybrid/Reranked Search
- `GET /memories`, `POST /memories`, `GET /memories/{memory_id}`, `PATCH /memories/{memory_id}`, `DELETE /memories/{memory_id}`
- `POST /memories/{memory_id}/reindex`
- `POST /memories/search` -> combines vector similarity, lexical `tsvector`/`ts_rank_cd` scoring, and optional LLM reranking (`retrieval_mode`: `hybrid`, `hybrid_reranked`, `keyword`, or `keyword_fallback`)

## Grounded Chat & Controlled Agent Execution
- `POST /conversations`, `GET /conversations`, `GET /conversations/{conversation_id}/messages`
- `POST /chat/ask` (`Idempotency-Key` supported)
- `GET /agent/tools` -> returns allowlisted read-only and sensitive tool schemas
- `POST /agent/runs` -> enqueues `process_agent_run`
- `GET /agent/runs/{agent_run_id}` -> returns `status` (`queued`, `running`, `awaiting_approval`, `completed`, `failed`), `tools_used`, `approval_status`, `pending_action`, `result`
- `POST /agent/runs/{agent_run_id}/approval` -> `{ "decision": "approve" | "reject" }`, resumes sensitive tool execution or cancellation

## Admin & Health
- `GET /admin/llm/providers`, `PATCH /admin/llm/config` (supports `groq`, `google`, `openai`, `anthropic`)
- `GET /health/live`, `GET /health/ready`
