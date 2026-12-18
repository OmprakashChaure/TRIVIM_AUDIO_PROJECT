# SRS-AIML-001 Implementation Mapping (Sections 7.3 - 7.13 & 8.x)

This document maps the AI/ML & Privacy requirements in `SRS-AIML-001` to implemented modules in Memo:

| SRS Section | Capability | Implementation |
| --- | --- | --- |
| §7.3 - §7.4 | Audio capture, FFmpeg/WebRTC VAD preprocessing, ASR | `backend/app/modules/audio/preprocessing.py`, `backend/app/modules/transcription/service.py` (Deepgram Nova-3 `language=multi`, Whisper fallback) |
| §7.5 | Speaker Diarization (`speaker_1`, `speaker_2`, no unapproved biometrics) | `deepgram` `diarize=true` utterance grouping & fallback diarizer (`§8.3` compliant) |
| §7.6 - §7.7 | Structured Memory Extraction & Grounding | `backend/app/modules/memory/service.py`, linked 1-to-1 via `recording_id`, `transcript_id`, `source_segment_ids` |
| §7.8 | Embeddings without mandatory OpenAI key | `backend/app/modules/embeddings/service.py` (`local` n-gram projection, `huggingface`/`Qwen/Qwen3-Embedding-0.6B`, `openai`) |
| §7.9 | Hybrid Search, PostgreSQL `tsvector` & Reranking | `backend/app/api/v1/endpoints/routes.py` (`GIN tsvector` + `pgvector` cosine similarity) + `backend/app/modules/retrieval/reranker.py` |
| §7.10 | Multi-provider LLM Orchestration & Grounded RAG | `backend/app/modules/llm_providers/orchestrator.py` (Groq, Google Gemini, OpenAI, Anthropic — no Ollama) |
| §7.11 | Controlled Agent & MCP Tool Execution with Approval Gate | `backend/app/modules/agents/` (`mcp_client.py`, `tools.py`, `orchestrator.py`) + `/api/v1/agent/runs/*` |
| §7.12 - §7.13 | Job Lifecycle, Idempotency & Audit Logging | `backend/app/workers/handlers.py`, `IdempotencyRecord`, `AuditEvent` |
| §8.9 | Automated AI Quality Evaluation | `backend/scripts/evaluate_ai.py`, `backend/tests/fixtures/eval_dataset.json` (WER, DER, Recall@K, MRR, nDCG@K, schema validity) |
