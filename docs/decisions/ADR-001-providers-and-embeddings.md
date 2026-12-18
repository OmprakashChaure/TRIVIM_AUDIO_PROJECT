# ADR-001: Inference Providers, Deepgram Nova-3, and Local Embeddings

## Status
Accepted

## Context
Memo requires multilingual meeting transcription with speaker separation, low-latency LLM reasoning for summaries and grounded Q&A, vector retrieval without forcing paid OpenAI credentials, and SRS §2.1 compliance (no Ollama dependency).

## Decision
1. **ASR & Diarization**: Deepgram (`model=nova-3`, `language=multi`, `smart_format=true`, `diarize=true`) as primary cloud ASR engine, with Groq/OpenAI Whisper adapters as secondary options.
2. **Primary LLM**: Groq Cloud OpenAI-compatible chat completions (`openai/gpt-oss-20b` default) alongside Google Gemini, OpenAI, and Anthropic adapters.
3. **Embeddings**: Deterministic L2-normalized local n-gram projection (`EMBEDDING_PROVIDER=local`, 1536d) as zero-dependency default compatible with `pgvector VECTOR(1536)`, plus optional HuggingFace (`Qwen/Qwen3-Embedding-0.6B`) and OpenAI `text-embedding-3-small`.
4. **Hybrid Retrieval**: PostgreSQL `tsvector` GIN full-text ranking + vector similarity + optional LLM reranker (`FR-085`).

## Consequences
- Every user recording can be transcribed, diarized, summarized, embedded, and searched out of the box using only Deepgram + Groq keys.
- Switching between `local`, `huggingface`, and `openai` embeddings is configuration-driven.
