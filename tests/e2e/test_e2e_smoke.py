import io
import json
import os
from pathlib import Path
import sys
import tempfile
import wave

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[2]
BACKEND_ROOT = REPO_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

if "memo-backend-tests-" not in os.environ.get("DATABASE_URL", ""):
    e2e_data = Path(tempfile.gettempdir()) / f"memo-e2e-tests-{os.getpid()}"
    e2e_data.mkdir(parents=True, exist_ok=True)
    os.environ["DATABASE_URL"] = f"sqlite:///{(e2e_data / 'memo_e2e.db').as_posix()}"
    os.environ["APP_DATA_DIR"] = str(e2e_data)
    os.environ["APP_ENV"] = "development"
    os.environ["CELERY_TASK_ALWAYS_EAGER"] = "1"
    os.environ["DEEPGRAM_API_KEY"] = ""
    os.environ["GROQ_API_KEY"] = ""
    os.environ["OPENAI_API_KEY"] = ""

from app import main  # noqa: E402
from app.api.v1.endpoints import routes  # noqa: E402
from app.modules.agents import orchestrator as agent_orchestrator  # noqa: E402
from app.modules.embeddings import service as embedding_service  # noqa: E402
from app.workers import handlers  # noqa: E402


def test_e2e_recording_search_and_agent_approval(monkeypatch):
    monkeypatch.setattr(embedding_service, "EMBEDDING_PROVIDER", "local")
    monkeypatch.setattr(
        handlers,
        "transcribe_audio",
        lambda *_args, **_kwargs: {
            "language": "en",
            "text": "Speaker one confirmed Deepgram multi-language setup. Speaker two approved Groq summarization.",
            "segments": [
                {"segment_id": "seg-1", "text": "Speaker one confirmed Deepgram multi-language setup.", "start_time": 0.0, "end_time": 2.8, "speaker_id": "speaker_1"},
                {"segment_id": "seg-2", "text": "Speaker two approved Groq summarization.", "start_time": 2.9, "end_time": 5.5, "speaker_id": "speaker_2"},
            ],
        },
    )
    monkeypatch.setattr(
        handlers,
        "extract_memories",
        lambda *_args, **_kwargs: {
            "summary": "Multilingual ASR and Groq LLM sign-off",
            "memories": [
                {
                    "title": "Deepgram & Groq Sign-off",
                    "content": "Deepgram Nova-3 handles multilingual diarization and Groq powers summaries.",
                    "memory_type": "semantic",
                    "topics": ["asr", "llm"],
                    "entities": ["Deepgram", "Groq"],
                    "decisions": ["Use Deepgram Nova-3 + Groq"],
                    "action_items": ["Monitor WER and DER weekly"],
                    "source_segment_ids": ["seg-1", "seg-2"],
                }
            ],
        },
    )

    agent_turns = iter(
        [
            json.dumps(
                {
                    "action": "tool_call",
                    "tool": "create_memory",
                    "arguments": {
                        "title": "Schedule Weekly ASR Benchmark",
                        "content": "Run python backend/scripts/evaluate_ai.py every Friday.",
                        "memory_type": "task",
                        "topics": ["evaluation"],
                    },
                    "reason": "Save the follow-up benchmark reminder requested by the user.",
                }
            )
        ]
    )
    monkeypatch.setattr(agent_orchestrator, "generate_text", lambda *_args, **_kwargs: next(agent_turns))
    monkeypatch.setattr(routes, "_credential_configured", lambda provider: provider in {"groq", "deepgram"})

    with TestClient(main.app) as client:
        reg = client.post(
            "/api/v1/auth/register",
            json={"email": "e2e-user@example.com", "password": "Password123!"},
        )
        assert reg.status_code in (200, 201)
        token = reg.json()["data"]["access_token"]
        headers = {"Authorization": f"Bearer {token}"}

        consent = client.patch("/api/v1/users/me/consent", headers=headers, json={"external_processing_consent": True})
        assert consent.status_code == 200

        rec = client.post(
            "/api/v1/recordings",
            headers=headers,
            json={"title": "E2E Architecture Sync", "source_type": "upload"},
        )
        assert rec.status_code == 201
        recording_id = rec.json()["data"]["recording_id"]

        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(16_000)
            wav_file.writeframes(b"\x00\x00" * 16_000)

        upload = client.put(
            f"/api/v1/recordings/{recording_id}/audio",
            headers=headers,
            files={"file": ("sync.wav", wav_buf.getvalue(), "audio/wav")},
        )
        assert upload.status_code == 200

        proc = client.post(
            f"/api/v1/recordings/{recording_id}/process",
            headers=headers,
            json={"enable_diarization": True},
        )
        assert proc.status_code == 202

        tr = client.get(f"/api/v1/recordings/{recording_id}/transcript", headers=headers)
        assert tr.status_code == 200
        assert len(tr.json()["data"]["segments"]) == 2
        assert tr.json()["data"]["segments"][1]["speaker_id"] == "speaker_2"

        search = client.post("/api/v1/memories/search", headers=headers, json={"query": "Deepgram Groq", "top_k": 5})
        assert search.status_code == 200
        assert len(search.json()["data"]["results"]) >= 1

        run = client.post(
            "/api/v1/agent/runs",
            headers=headers,
            json={"task": "Create an action item to run the weekly ASR benchmark"},
        )
        assert run.status_code == 202
        run_id = run.json()["data"]["agent_run_id"]

        status_res = client.get(f"/api/v1/agent/runs/{run_id}", headers=headers)
        assert status_res.status_code == 200
        assert status_res.json()["data"]["status"] == "awaiting_approval"
        assert status_res.json()["data"]["pending_action"]["tool"] == "create_memory"

        approve = client.post(
            f"/api/v1/agent/runs/{run_id}/approval",
            headers=headers,
            json={"decision": "approve"},
        )
        assert approve.status_code == 200
        assert approve.json()["data"]["approval_status"] == "approved"
        assert approve.json()["data"]["status"] == "completed"
