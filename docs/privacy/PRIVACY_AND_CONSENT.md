# Privacy, Consent & Audio Retention Policy

1. **Explicit Consent (`external_processing_consent`)**:
   External cloud inference (Deepgram ASR, Groq/Google/OpenAI/Anthropic LLMs, external MCP servers) is blocked with HTTP `403 CONSENT_REQUIRED` unless the authenticated user explicitly enables `external_processing_consent` in Settings (`PATCH /api/v1/users/me/consent`).
2. **Speaker Anonymity (SRS §8.3 / FR-043)**:
   Diarization assigns generic per-session speaker labels (`speaker_1`, `speaker_2`) and never performs biometric voiceprint identity inference.
3. **Human-in-the-Loop Agent Gate (SRS §7.11)**:
   Sensitive agent actions (`create_memory`, `delete_memory`, external MCP write tools) pause in `awaiting_approval` until approved via `POST /api/v1/agent/runs/{agent_run_id}/approval`.
4. **Retention & Erasure**:
   Raw uploaded audio is purged after `AUDIO_RETENTION_DAYS` by `_cleanup_expired_audio`; users can export (`POST /users/me/export`) or permanently delete all data (`DELETE /users/me/data`).
