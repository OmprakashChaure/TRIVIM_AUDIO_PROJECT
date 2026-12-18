# Database Schema (`PostgreSQL` + `pgvector` + `tsvector`)

Core entity relationships defined in `backend/app/infrastructure/database/models.py` and `database/schema.sql`:

- **`users`**: Account credentials, role (`user`/`admin`), and explicit `external_processing_consent`.
- **`recordings`**: Audio session metadata, retention timestamp (`audio_uploaded_at`), and processing state.
- **`transcripts`**: Strict 1-to-1 per recording (`recording_id VARCHAR(36) UNIQUE REFERENCES recordings(id) ON DELETE CASCADE`), storing `language`, `full_text`, and diarized `segments` JSON.
- **`memories`**: Extracted episodic/semantic/action items linked back to `recording_id`, `transcript_id`, `source_segment_ids`, `source_start_time`, and `source_end_time`, plus `embedding VECTOR(1536)` and a GIN `tsvector` index over `coalesce(title,'') || ' ' || coalesce(content,'') || ' ' || coalesce(summary,'')`.
- **`conversations` & `messages`**: Chat and agent interaction logs with source attribution (`sources` JSON).
- **`jobs`**: Asynchronous Celery/eager task state (`audio_processing`, `chat_processing`, `agent_run`, `memory_reindex`, `data_export`, `user_deletion`), including `awaiting_approval` state for sensitive agent actions.
- **`idempotency_records` & `audit_events`**: Replay protection and compliance audit trail (`agent.approval_requested`, `agent.tool_executed`, `agent.tool_approved`, `agent.tool_rejected`, `recording.audio_expired`).
