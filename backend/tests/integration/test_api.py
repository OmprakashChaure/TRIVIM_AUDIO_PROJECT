import io
import json
import uuid
import wave
import zipfile
from datetime import datetime, timedelta, timezone

import pytest
from kombu.exceptions import OperationalError
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import main
from app.api.v1.endpoints import agents, conversations, memories, recordings, routes
from app.infrastructure.database.models import AuditEvent, Job, Memory, Recording, Transcript
from app.modules.llm_providers.base import ProviderFailure
from app.infrastructure.database.session import SessionLocal
from app.workers.celery_app import celery_app
from app.workers import handlers
from app.workers import tasks


@pytest.fixture(scope="module")
def client():
    with TestClient(main.app) as test_client:
        yield test_client


@pytest.fixture(autouse=True)
def isolate_rate_limit_buckets():
    routes._RATE_LIMIT_HITS.clear()
    yield
    routes._RATE_LIMIT_HITS.clear()


def register(client: TestClient) -> tuple[str, str]:
    email = f"{uuid.uuid4()}@example.com"
    response = client.post(
        "/api/v1/auth/register",
        json={"email": email, "password": "correct horse battery"},
    )
    assert response.status_code == 201
    data = response.json()["data"]
    return data["access_token"], data["user"]["user_id"]


def auth(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def make_wav_bytes() -> bytes:
    output = io.BytesIO()
    with wave.open(output, "wb") as audio_file:
        audio_file.setnchannels(1)
        audio_file.setsampwidth(2)
        audio_file.setframerate(16_000)
        audio_file.writeframes(b"\x00\x00" * 16_000)
    return output.getvalue()


def test_registration_authentication_and_revocation(client: TestClient):
    token, user_id = register(client)
    assert client.get("/api/v1/auth/me", headers=auth(token)).json()["data"]["user_id"] == user_id

    logged_out = client.post("/api/v1/auth/logout", headers=auth(token))
    assert logged_out.status_code == 200
    assert client.get("/api/v1/auth/me", headers=auth(token)).status_code == 401


def test_audio_upload_processing_and_owner_scoped_transcript(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    token, _user_id = register(client)
    headers = auth(token)
    client.patch(
        "/api/v1/users/me/consent",
        headers=headers,
        json={"external_processing_consent": True},
    )
    recording = client.post(
        "/api/v1/recordings",
        headers=headers,
        json={"title": "Project meeting", "source_type": "upload"},
    ).json()["data"]
    uploaded = client.put(
        f"/api/v1/recordings/{recording['recording_id']}/audio",
        headers=headers,
        files={"file": ("meeting.wav", io.BytesIO(make_wav_bytes()), "audio/wav")},
    )
    assert uploaded.status_code == 200
    recording_view = client.get(
        f"/api/v1/recordings/{recording['recording_id']}",
        headers=headers,
    ).json()["data"]
    uploaded_at = datetime.fromisoformat(recording_view["audio_uploaded_at"])
    expires_at = datetime.fromisoformat(recording_view["audio_expires_at"])
    assert expires_at - uploaded_at == timedelta(days=30)

    monkeypatch.setattr(
        handlers,
        "transcribe_audio",
        lambda _path, _content_type, _diarization=False: {
            "text": "The project deadline is Friday.",
            "language": "en",
            "segments": [
                {
                    "segment_id": "0",
                    "text": "The project deadline is Friday.",
                    "start_time": 1.25,
                    "end_time": 2.75,
                    "speaker_id": "speaker_1",
                }
            ],
        },
    )
    monkeypatch.setattr(
        handlers,
        "extract_memories",
        lambda _transcript, _provider, _model, _segments: {
            "summary": "The project deadline is Friday.",
            "memories": [
                {
                    "title": "Project deadline",
                    "content": "The project deadline is Friday.",
                    "memory_type": "episodic",
                    "topics": ["project"],
                    "entities": [],
                    "decisions": [],
                    "action_items": [],
                    "source_segment_ids": ["0"],
                }
            ],
        },
    )
    processed = client.post(
        f"/api/v1/recordings/{recording['recording_id']}/process",
        headers=headers,
        json={"enable_diarization": True},
    )
    assert processed.status_code == 202
    job_id = processed.json()["data"]["job_id"]
    job = client.get(f"/api/v1/jobs/{job_id}", headers=headers).json()["data"]
    assert job["status"] == "completed"
    assert len(job["result"]["memory_ids"]) == 1
    memory = client.get(
        f"/api/v1/memories/{job['result']['memory_ids'][0]}",
        headers=headers,
    ).json()["data"]
    assert memory["source"]["segment_ids"] == ["0"]
    assert memory["source"]["start_time"] == 1.25
    assert memory["source"]["end_time"] == 2.75

    transcript = client.get(
        f"/api/v1/recordings/{recording['recording_id']}/transcript",
        headers=headers,
    )
    assert transcript.status_code == 200
    assert transcript.json()["data"]["segments"][0]["speaker_id"] == "speaker_1"

    other_token, _ = register(client)
    assert client.get(
        f"/api/v1/recordings/{recording['recording_id']}/transcript",
        headers=auth(other_token),
    ).status_code == 404


def test_audio_upload_rejects_mismatched_or_corrupt_file(client: TestClient):
    token, _user_id = register(client)
    headers = auth(token)
    recording = client.post(
        "/api/v1/recordings",
        headers=headers,
        json={"title": "Invalid audio", "source_type": "upload"},
    ).json()["data"]

    response = client.put(
        f"/api/v1/recordings/{recording['recording_id']}/audio",
        headers=headers,
        files={"file": ("bad.wav", io.BytesIO(b"not a valid WAV"), "audio/wav")},
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "INVALID_AUDIO_FORMAT"
    saved = client.get(
        f"/api/v1/recordings/{recording['recording_id']}",
        headers=headers,
    ).json()["data"]
    assert saved["status"] == "created"
    assert saved["has_audio"] is False


def test_audio_upload_accepts_padded_mp3_and_ffmpeg_probed_aliases(client: TestClient):
    token, _user_id = register(client)
    headers = auth(token)

    recording_mp3 = client.post(
        "/api/v1/recordings",
        headers=headers,
        json={"title": "MP3 alias upload", "source_type": "upload"},
    ).json()["data"]
    padded_mp3 = (b"\x00" * 64) + b"\xff\xfb\x90\x00" + (b"\x00" * 128)
    resp_mp3 = client.put(
        f"/api/v1/recordings/{recording_mp3['recording_id']}/audio",
        headers=headers,
        files={"file": ("voice.mp3", io.BytesIO(padded_mp3), "audio/mp3")},
    )
    assert resp_mp3.status_code == 200, resp_mp3.text

    recording_m4a = client.post(
        "/api/v1/recordings",
        headers=headers,
        json={"title": "M4A octet upload", "source_type": "upload"},
    ).json()["data"]
    fake_m4a_header = b"\x00\x00\x00\x20ftypM4A " + (b"\x00" * 32)
    resp_m4a = client.put(
        f"/api/v1/recordings/{recording_m4a['recording_id']}/audio",
        headers=headers,
        files={"file": ("meeting.m4a", io.BytesIO(fake_m4a_header), "application/octet-stream")},
    )
    assert resp_m4a.status_code == 200, resp_m4a.text

    recording_mismatched = client.post(
        "/api/v1/recordings",
        headers=headers,
        json={"title": "Valid WAV with mismatched MIME", "source_type": "upload"},
    ).json()["data"]
    resp_wav_alias = client.put(
        f"/api/v1/recordings/{recording_mismatched['recording_id']}/audio",
        headers=headers,
        files={"file": ("call.aac", io.BytesIO(make_wav_bytes()), "audio/aac")},
    )
    assert resp_wav_alias.status_code == 200, resp_wav_alias.text


def test_memory_search_update_and_async_deletion(client: TestClient):
    token, _user_id = register(client)
    headers = auth(token)
    created = client.post(
        "/api/v1/memories",
        headers=headers,
        json={
            "title": "Launch date",
            "content": "The product launch is scheduled for Friday.",
            "summary": "Launch on Friday.",
            "memory_type": "semantic",
        },
    ).json()["data"]
    memory_id = created["memory_id"]

    search = client.post(
        "/api/v1/memories/search",
        headers=headers,
        json={"query": "product launch Friday", "top_k": 5},
    ).json()["data"]
    assert search["retrieval_mode"] == "keyword"
    assert search["results"][0]["memory_id"] == memory_id

    updated = client.patch(
        f"/api/v1/memories/{memory_id}",
        headers=headers,
        json={"title": "Updated launch date"},
    )
    assert updated.status_code == 200
    deleted = client.delete(f"/api/v1/memories/{memory_id}", headers=headers)
    assert deleted.status_code == 202
    assert client.get(f"/api/v1/memories/{memory_id}", headers=headers).status_code == 404


def test_job_queue_failure_is_reported_and_preserves_memory(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    token, user_id = register(client)
    headers = auth(token)
    memory = client.post(
        "/api/v1/memories",
        headers=headers,
        json={"title": "Keep me", "content": "Queue outage test.", "memory_type": "semantic"},
    ).json()["data"]

    def unavailable(*_args, **_kwargs):
        raise OperationalError("Redis is unavailable.")

    task = celery_app.tasks["app.workers.tasks.delete_memory"]
    monkeypatch.setattr(task, "apply_async", unavailable)
    response = client.delete(f"/api/v1/memories/{memory['memory_id']}", headers=headers)

    assert response.status_code == 503
    assert response.json()["error"]["code"] == "JOB_QUEUE_UNAVAILABLE"
    with SessionLocal() as db:
        stored_memory = db.get(Memory, memory["memory_id"])
        job = db.scalar(
            select(Job).where(Job.user_id == user_id, Job.job_type == "memory_deletion")
        )
        assert stored_memory is not None and not stored_memory.is_deleted
        assert job is not None and job.status == "failed"
        assert job.error_code == "JOB_QUEUE_UNAVAILABLE"


def test_unhandled_worker_error_persists_failed_job(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    _token, user_id = register(client)
    with SessionLocal() as db:
        job = Job(user_id=user_id, job_type="memory_deletion", request_data={"memory_id": "missing"})
        db.add(job)
        db.commit()
        db.refresh(job)
        job_id = job.id

    def fail_job(_job_id: str) -> None:
        raise RuntimeError("Unexpected worker error.")

    monkeypatch.setattr(handlers, "_delete_memory_job", fail_job)
    with pytest.raises(RuntimeError, match="Unexpected worker error"):
        tasks.delete_memory.run(job_id)

    with SessionLocal() as db:
        job = db.get(Job, job_id)
        assert job is not None and job.status == "failed"
        assert job.error_code == "JOB_EXECUTION_FAILED"


def test_failed_job_can_be_retried_with_a_bounded_attempt_count(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    token, user_id = register(client)
    with SessionLocal() as db:
        retryable = Job(
            user_id=user_id,
            job_type="memory_deletion",
            status="failed",
            request_data={"memory_id": "already-removed"},
            error_code="DATA_DELETION_FAILED",
            error_message="Temporary failure.",
        )
        exhausted = Job(
            user_id=user_id,
            job_type="memory_deletion",
            status="failed",
            retry_count=3,
            request_data={"memory_id": "already-removed"},
        )
        unavailable = Job(
            user_id=user_id,
            job_type="memory_deletion",
            status="failed",
            request_data={"memory_id": "already-removed"},
        )
        db.add_all([retryable, exhausted, unavailable])
        db.commit()
        retryable_id = retryable.id
        exhausted_id = exhausted.id
        unavailable_id = unavailable.id

    response = client.post(f"/api/v1/jobs/{retryable_id}/retry", headers=auth(token))
    assert response.status_code == 202
    assert response.json()["data"]["retry_count"] == 1
    handlers._delete_memory_job(retryable_id)
    with SessionLocal() as db:
        retried_job = db.get(Job, retryable_id)
        assert retried_job is not None and retried_job.status == "completed"
    assert client.post(f"/api/v1/jobs/{exhausted_id}/retry", headers=auth(token)).status_code == 409

    def unavailable_broker(*_args, **_kwargs):
        raise OperationalError("Redis is unavailable.")

    task = celery_app.tasks["app.workers.tasks.delete_memory"]
    monkeypatch.setattr(task, "apply_async", unavailable_broker)
    response = client.post(f"/api/v1/jobs/{unavailable_id}/retry", headers=auth(token))
    assert response.status_code == 503
    with SessionLocal() as db:
        unavailable_job = db.get(Job, unavailable_id)
        assert unavailable_job is not None
        assert unavailable_job.status == "failed"
        assert unavailable_job.retry_count == 0


def test_audio_job_retry_reuses_transcript_and_does_not_duplicate_memories(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    token, user_id = register(client)
    headers = auth(token)
    client.patch(
        "/api/v1/users/me/consent",
        headers=headers,
        json={"external_processing_consent": True},
    )
    with SessionLocal() as db:
        recording = Recording(
            user_id=user_id,
            title="Retry recording",
            source_type="upload",
            status="transcribed",
            audio_path="unused-after-transcription.wav",
            content_type="audio/wav",
        )
        db.add(recording)
        db.flush()
        transcript = Transcript(
            user_id=user_id,
            recording_id=recording.id,
            full_text="The deadline is Friday.",
            segments=[
                {
                    "segment_id": "0",
                    "text": "The deadline is Friday.",
                    "start_time": 1.0,
                    "end_time": 2.0,
                }
            ],
        )
        job = Job(
            user_id=user_id,
            job_type="audio_processing",
            status="failed",
            request_data={"recording_id": recording.id},
        )
        db.add_all([transcript, job])
        db.commit()
        recording_id = recording.id
        transcript_id = transcript.id
        job_id = job.id

    def unexpected_transcription(*_args, **_kwargs):
        raise AssertionError("A retry with an existing transcript must not transcribe audio again.")

    monkeypatch.setattr(handlers, "transcribe_audio", unexpected_transcription)
    monkeypatch.setattr(handlers, "OPENAI_API_KEY", "")
    monkeypatch.setattr(
        handlers,
        "extract_memories",
        lambda *_args: {
            "summary": "The deadline is Friday.",
            "memories": [
                {
                    "title": "Deadline",
                    "content": "The deadline is Friday.",
                    "memory_type": "semantic",
                    "topics": [],
                    "entities": [],
                    "decisions": [],
                    "action_items": [],
                    "source_segment_ids": ["0"],
                }
            ],
        },
    )

    handlers._audio_processing_job(job_id)
    handlers._audio_processing_job(job_id)

    with SessionLocal() as db:
        assert db.scalar(select(Transcript).where(Transcript.recording_id == recording_id)).id == transcript_id
        assert len(db.scalars(select(Memory).where(Memory.recording_id == recording_id)).all()) == 1
        stored_job = db.get(Job, job_id)
        assert stored_job is not None and stored_job.status == "completed"


def test_audio_retention_removes_raw_file_but_keeps_transcript_and_memory(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    _token, user_id = register(client)
    monkeypatch.setattr(handlers, "UPLOAD_DIR", tmp_path)
    expired_path = tmp_path / "expired.wav"
    recent_path = tmp_path / "recent.wav"
    active_path = tmp_path / "active.wav"
    expired_path.write_bytes(b"expired audio")
    recent_path.write_bytes(b"recent audio")
    active_path.write_bytes(b"audio still being processed")
    uploaded_at = datetime.now(timezone.utc)
    with SessionLocal() as db:
        expired = Recording(
            user_id=user_id,
            title="Expired audio",
            source_type="upload",
            status="completed",
            audio_path=str(expired_path),
            audio_uploaded_at=uploaded_at - timedelta(days=31),
        )
        recent = Recording(
            user_id=user_id,
            title="Recent audio",
            source_type="upload",
            status="completed",
            audio_path=str(recent_path),
            audio_uploaded_at=uploaded_at - timedelta(days=29),
        )
        active = Recording(
            user_id=user_id,
            title="Active processing",
            source_type="upload",
            status="processing",
            audio_path=str(active_path),
            audio_uploaded_at=uploaded_at - timedelta(days=31),
        )
        db.add_all([expired, recent, active])
        db.flush()
        active_job = Job(
            user_id=user_id,
            job_type="audio_processing",
            status="running",
            request_data={"recording_id": active.id},
        )
        db.add(active_job)
        transcript = Transcript(
            user_id=user_id,
            recording_id=expired.id,
            full_text="Transcript retained after audio expiration.",
        )
        db.add(transcript)
        db.flush()
        memory = Memory(
            user_id=user_id,
            recording_id=expired.id,
            transcript_id=transcript.id,
            title="Retained memory",
            content="The transcript and memory should remain.",
            memory_type="semantic",
        )
        db.add(memory)
        db.commit()
        expired_id = expired.id
        recent_id = recent.id
        active_id = active.id
        transcript_id = transcript.id
        memory_id = memory.id

    assert handlers._cleanup_expired_audio() == 1

    with SessionLocal() as db:
        expired = db.get(Recording, expired_id)
        recent = db.get(Recording, recent_id)
        active = db.get(Recording, active_id)
        assert expired is not None and expired.audio_path is None
        assert recent is not None and recent.audio_path == str(recent_path)
        assert active is not None and active.audio_path == str(active_path)
        assert db.get(Transcript, transcript_id) is not None
        assert db.get(Memory, memory_id) is not None
        assert db.scalar(
            select(AuditEvent).where(
                AuditEvent.event_type == "recording.audio_expired",
                AuditEvent.resource_id == expired_id,
            )
        ) is not None
    assert not expired_path.exists()
    assert recent_path.exists()
    assert active_path.exists()


def test_chat_returns_validated_memory_sources(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    token, _user_id = register(client)
    headers = auth(token)
    client.patch(
        "/api/v1/users/me/consent",
        headers=headers,
        json={"external_processing_consent": True},
    )
    memory = client.post(
        "/api/v1/memories",
        headers=headers,
        json={
            "title": "Launch deadline",
            "content": "The launch deadline is Friday.",
            "summary": "Deadline is Friday.",
            "memory_type": "semantic",
        },
    ).json()["data"]
    conversation = client.post(
        "/api/v1/conversations",
        headers=headers,
        json={"title": "Project questions"},
    ).json()["data"]

    monkeypatch.setattr(routes, "embed_text", lambda _text: None)
    monkeypatch.setattr(
        handlers,
        "generate_text",
        lambda *_args, **_kwargs: json.dumps(
            {
                "answer": "The launch deadline is Friday.",
                "source_memory_ids": [f"[memory_id={memory['memory_id']}]", "hallucinated-id"],
            }
        ),
    )
    response = client.post(
        f"/api/v1/conversations/{conversation['conversation_id']}/messages",
        headers=headers,
        json={"message": "When is the launch deadline?"},
    )
    assert response.status_code == 202
    job = client.get(f"/api/v1/jobs/{response.json()['data']['job_id']}", headers=headers).json()["data"]
    assert job["status"] == "completed"
    assert job["result"]["sources"][0]["memory_id"] == memory["memory_id"]


def test_export_and_user_data_deletion(client: TestClient):
    token, user_id = register(client)
    headers = auth(token)
    client.post(
        "/api/v1/memories",
        headers=headers,
        json={"title": "Export me", "content": "A test note.", "memory_type": "semantic"},
    )

    export = client.post("/api/v1/exports", headers=headers).json()["data"]
    status_data = client.get(f"/api/v1/exports/{export['export_id']}", headers=headers).json()["data"]
    assert status_data["status"] == "completed"
    archive = client.get(status_data["download_url"], headers=headers)
    assert archive.status_code == 200
    with zipfile.ZipFile(io.BytesIO(archive.content)) as zipped:
        contents = json.loads(zipped.read("user-data.json"))
    assert contents["memories"][0]["title"] == "Export me"

    deletion = client.delete("/api/v1/users/me/data", headers=headers)
    assert deletion.status_code == 202
    assert client.get("/api/v1/memories", headers=headers).json()["data"]["items"] == []
    with SessionLocal() as db:
        event_types = set(
            db.scalars(
                select(AuditEvent.event_type).where(AuditEvent.user_id == user_id)
            ).all()
        )
    assert "auth.registered" in event_types
    assert "user.data_deletion_requested" in event_types


def test_api_contract_pagination_metadata_idempotency_and_agent_runs(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    token, _user_id = register(client)
    headers = auth(token)
    client.patch(
        "/api/v1/users/me/consent",
        headers=headers,
        json={"external_processing_consent": True},
    )

    recording = client.post(
        "/api/v1/recordings",
        headers=headers,
        json={
            "title": "Contract recording",
            "source_type": "upload",
            "started_at": datetime.now(timezone.utc).isoformat(),
        },
    ).json()["data"]
    assert recording["started_at"] is not None
    upload = client.put(
        f"/api/v1/recordings/{recording['recording_id']}/audio",
        headers=headers,
        files={"file": ("sample.wav", io.BytesIO(make_wav_bytes()), "audio/wav")},
        data={"metadata": json.dumps({"sample_rate_hz": 16000, "channels": 1})},
    )
    assert upload.status_code == 200
    stored_recording = client.get(
        f"/api/v1/recordings/{recording['recording_id']}",
        headers=headers,
    ).json()["data"]
    assert stored_recording["audio_metadata"]["sample_rate_hz"] == 16_000
    assert stored_recording["audio_metadata"]["channels"] == 1

    client.post(
        "/api/v1/recordings",
        headers=headers,
        json={"title": "Second recording", "source_type": "upload"},
    )
    recording_page = client.get("/api/v1/recordings?page_size=1", headers=headers).json()["data"]
    assert len(recording_page["items"]) == 1
    assert recording_page["pagination"]["has_more"] is True
    assert recording_page["pagination"]["next_page_token"] is not None
    filtered = client.get(
        "/api/v1/recordings?from_date=2099-01-01T00:00:00Z",
        headers=headers,
    ).json()["data"]
    assert filtered["items"] == []

    conversation = client.post(
        "/api/v1/conversations",
        headers=headers,
        json={"title": "Idempotency test"},
    ).json()["data"]
    monkeypatch.setattr(conversations, "enqueue_job", lambda *_args, **_kwargs: None)
    idempotency_headers = {**headers, "Idempotency-Key": str(uuid.uuid4())}
    message_url = f"/api/v1/conversations/{conversation['conversation_id']}/messages"
    first = client.post(message_url, headers=idempotency_headers, json={"message": "Remember this."})
    replay = client.post(message_url, headers=idempotency_headers, json={"message": "Remember this."})
    conflict = client.post(message_url, headers=idempotency_headers, json={"message": "Different request."})
    assert first.status_code == 202
    assert replay.status_code == 202
    assert replay.json()["data"]["job_id"] == first.json()["data"]["job_id"]
    assert conflict.status_code == 409
    message_page = client.get(f"{message_url}?page_size=1", headers=headers).json()["data"]
    assert len(message_page["items"]) == 1

    monkeypatch.setattr(agents, "enqueue_job", lambda *_args, **_kwargs: None)
    agent_run = client.post(
        "/api/v1/agent/runs",
        headers=headers,
        json={"task": "Summarize my recent notes."},
    )
    assert agent_run.status_code == 202
    run_data = agent_run.json()["data"]
    assert run_data["status"] == "queued"
    run_status = client.get(
        f"/api/v1/agent/runs/{run_data['agent_run_id']}",
        headers=headers,
    ).json()["data"]
    assert run_status["tools_used"] == []
    approval = client.post(
        f"/api/v1/agent/runs/{run_data['agent_run_id']}/approval",
        headers=headers,
        json={"decision": "approve"},
    )
    assert approval.status_code == 409


def test_rate_limit_returns_retry_after_and_request_id(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    bucket = f"test-{uuid.uuid4()}"
    monkeypatch.setattr(routes, "_rate_limit_policy", lambda _method, _path: (bucket, 1, 60))

    assert client.get("/api/v1/health/live").status_code == 200
    limited = client.get("/api/v1/health/live")
    assert limited.status_code == 429
    assert limited.headers["Retry-After"]
    assert limited.headers["X-Request-ID"] == limited.json()["error"]["request_id"]


def test_hybrid_search_and_source_filters(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    token, user_id = register(client)
    headers = auth(token)
    client.patch(
        "/api/v1/users/me/consent",
        headers=headers,
        json={"external_processing_consent": True},
    )
    with SessionLocal() as db:
        first_recording = Recording(user_id=user_id, title="Launch meeting")
        second_recording = Recording(user_id=user_id, title="Planning meeting")
        db.add_all([first_recording, second_recording])
        db.flush()
        first_transcript = Transcript(
            user_id=user_id,
            recording_id=first_recording.id,
            full_text="The launch will happen Friday.",
        )
        second_transcript = Transcript(
            user_id=user_id,
            recording_id=second_recording.id,
            full_text="The project plan was discussed.",
        )
        db.add_all([first_transcript, second_transcript])
        db.flush()
        first_memory = Memory(
            user_id=user_id,
            recording_id=first_recording.id,
            transcript_id=first_transcript.id,
            title="Launch schedule",
            content="The launch meeting is Friday.",
            summary="Launch on Friday.",
            memory_type="semantic",
            embedding=[1.0, 0.0],
            embedding_status="indexed",
        )
        second_memory = Memory(
            user_id=user_id,
            recording_id=second_recording.id,
            transcript_id=second_transcript.id,
            title="Planning notes",
            content="Notes about an unrelated project.",
            summary="Project planning.",
            memory_type="semantic",
            embedding=[0.8, 0.6],
            embedding_status="indexed",
        )
        db.add_all([first_memory, second_memory])
        db.commit()
        first_recording_id = first_recording.id
        second_recording_id = second_recording.id
        first_memory_id = first_memory.id
        second_memory_id = second_memory.id

    monkeypatch.setattr(routes, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(routes, "embed_text", lambda _query: [1.0, 0.0])
    hybrid = client.post(
        "/api/v1/memories/search",
        headers=headers,
        json={"query": "launch Friday", "top_k": 5},
    ).json()["data"]
    assert hybrid["retrieval_mode"] == "hybrid"
    assert hybrid["results"][0]["memory_id"] == first_memory_id

    filtered_search = client.post(
        "/api/v1/memories/search",
        headers=headers,
        json={
            "query": "launch Friday",
            "filters": {"recording_id": second_recording_id},
        },
    ).json()["data"]
    assert [item["memory_id"] for item in filtered_search["results"]] == [second_memory_id]
    assert filtered_search["results"][0]["source"]["recording_id"] == second_recording_id

    filtered_list = client.get(
        f"/api/v1/memories?recording_id={first_recording_id}",
        headers=headers,
    ).json()["data"]
    assert [item["memory_id"] for item in filtered_list["items"]] == [first_memory_id]


def test_reindex_memory_recovers_from_missing_embedding(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    token, _user_id = register(client)
    headers = auth(token)
    client.patch(
        "/api/v1/users/me/consent",
        headers=headers,
        json={"external_processing_consent": True},
    )
    memory = client.post(
        "/api/v1/memories",
        headers=headers,
        json={"title": "Reindex me", "content": "An unindexed memory.", "memory_type": "semantic"},
    ).json()["data"]
    assert memory["embedding_status"] == "pending"
    monkeypatch.setattr(handlers, "embed_text", lambda _text: [0.1] * 1536)

    response = client.post(
        f"/api/v1/memories/{memory['memory_id']}/reindex",
        headers=headers,
    )
    assert response.status_code == 202
    job = client.get(f"/api/v1/jobs/{response.json()['data']['job_id']}", headers=headers).json()["data"]
    assert job["status"] == "completed"
    indexed = client.get(f"/api/v1/memories/{memory['memory_id']}", headers=headers).json()["data"]
    assert indexed["embedding_status"] == "indexed"


def test_embedding_failure_preserves_memory_and_uses_keyword_fallback(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    token, _user_id = register(client)
    headers = auth(token)
    client.patch(
        "/api/v1/users/me/consent",
        headers=headers,
        json={"external_processing_consent": True},
    )

    def embedding_failure(_text: str):
        raise ProviderFailure("EMBEDDING_GENERATION_FAILED", "Provider unavailable.")

    monkeypatch.setattr(memories, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(memories, "embed_text", embedding_failure)
    monkeypatch.setattr(routes, "OPENAI_API_KEY", "test-key")
    monkeypatch.setattr(routes, "embed_text", embedding_failure)
    created = client.post(
        "/api/v1/memories",
        headers=headers,
        json={"title": "Index failure", "content": "The project is due Friday.", "memory_type": "semantic"},
    ).json()["data"]
    assert created["embedding_status"] == "failed"

    search = client.post(
        "/api/v1/memories/search",
        headers=headers,
        json={"query": "project due Friday"},
    ).json()["data"]
    assert search["retrieval_mode"] == "keyword_fallback"
    assert search["results"][0]["memory_id"] == created["memory_id"]


def test_chat_says_when_no_memory_supports_answer(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    token, _user_id = register(client)
    headers = auth(token)
    client.patch(
        "/api/v1/users/me/consent",
        headers=headers,
        json={"external_processing_consent": True},
    )
    conversation = client.post(
        "/api/v1/conversations",
        headers=headers,
        json={"title": "No evidence"},
    ).json()["data"]
    provider_called = False

    def unexpected_provider_call(*_args, **_kwargs):
        nonlocal provider_called
        provider_called = True
        raise AssertionError("The provider should not be called without retrieved evidence.")

    monkeypatch.setattr(handlers, "generate_text", unexpected_provider_call)
    response = client.post(
        f"/api/v1/conversations/{conversation['conversation_id']}/messages",
        headers=headers,
        json={"message": "What color is my bicycle?"},
    )
    assert response.status_code == 202
    job = client.get(f"/api/v1/jobs/{response.json()['data']['job_id']}", headers=headers).json()["data"]
    assert job["status"] == "completed"
    assert "don't have enough information" in job["result"]["content"]
    assert job["result"]["sources"] == []
    assert provider_called is False


def test_transcription_completes_without_llm_key_and_supports_transcript_search(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    token, _user_id = register(client)
    headers = auth(token)

    monkeypatch.setattr(recordings, "DEEPGRAM_API_KEY", "dg-secret-never-exposed")
    monkeypatch.setattr(recordings, "resolved_asr_provider", lambda: "deepgram")
    caps = client.get("/api/v1/recordings/capabilities", headers=headers)
    assert caps.status_code == 200
    caps_data = caps.json()["data"]
    assert caps_data["asr_provider"] == "deepgram"
    assert caps_data["asr_configured"] is True
    assert caps_data["asr_model"] == "nova-3"
    assert caps_data["language_mode"] == "multi"
    assert caps_data["smart_format"] is True
    assert "dg-secret-never-exposed" not in caps.text

    rec = client.post(
        "/api/v1/recordings",
        headers=headers,
        json={"title": "Weekly sync", "source_type": "microphone"},
    ).json()["data"]
    assert client.put(
        f"/api/v1/recordings/{rec['recording_id']}/audio",
        headers=headers,
        files={"file": ("sync.wav", io.BytesIO(make_wav_bytes()), "audio/wav")},
    ).status_code == 200

    # Consent must still be enabled before calling external Deepgram ASR.
    denied = client.post(
        f"/api/v1/recordings/{rec['recording_id']}/process",
        headers=headers,
        json={"enable_diarization": True},
    )
    assert denied.status_code == 403

    client.patch(
        "/api/v1/users/me/consent",
        headers=headers,
        json={"external_processing_consent": True},
    )
    monkeypatch.setattr(
        handlers,
        "transcribe_audio",
        lambda _path, _content_type, _diarization=False: {
            "text": "Hinglish update: deploy scheduled for Tuesday.",
            "language": "hi",
            "duration_seconds": 8.0,
            "segments": [
                {
                    "segment_id": "0",
                    "text": "Hinglish update: deploy scheduled for Tuesday.",
                    "start_time": 0.5,
                    "end_time": 4.2,
                    "speaker_id": "speaker_1",
                    "confidence": 0.94,
                }
            ],
        },
    )

    processed = client.post(
        f"/api/v1/recordings/{rec['recording_id']}/process",
        headers=headers,
        json={"enable_diarization": True},
    )
    assert processed.status_code == 202
    job = client.get(f"/api/v1/jobs/{processed.json()['data']['job_id']}", headers=headers).json()["data"]
    assert job["status"] == "completed"
    assert job["result"]["extraction_skipped"] is True
    assert job["result"]["memory_ids"] == []

    rec_detail = client.get(f"/api/v1/recordings/{rec['recording_id']}", headers=headers).json()["data"]
    assert rec_detail["has_transcript"] is True
    assert rec_detail["transcript_language"] == "hi"
    assert "Tuesday" in rec_detail["transcript_preview"]

    searched = client.get("/api/v1/recordings?q=Tuesday", headers=headers).json()["data"]
    assert len(searched["items"]) == 1
    assert searched["items"][0]["recording_id"] == rec["recording_id"]

    updated = client.patch(
        f"/api/v1/recordings/{rec['recording_id']}",
        headers=headers,
        json={
            "title": "Renamed Weekly Sync",
            "speaker_names": {"speaker_1": "Rahul"},
            "notes": "Follow up on deployment checklist.",
            "template": "standup",
            "action_items_done": {"0:Deploy": True},
        },
    )
    assert updated.status_code == 200
    updated_data = updated.json()["data"]
    assert updated_data["title"] == "Renamed Weekly Sync"
    assert updated_data["audio_metadata"]["speaker_names"] == {"speaker_1": "Rahul"}
    assert updated_data["audio_metadata"]["notes"] == "Follow up on deployment checklist."
    assert updated_data["audio_metadata"]["template"] == "standup"

    other_token, _ = register(client)
    assert (
        client.patch(
            f"/api/v1/recordings/{rec['recording_id']}",
            headers=auth(other_token),
            json={"title": "Should fail"},
        ).status_code
        == 404
    )


def test_groq_config_local_embeddings_and_reranked_search(client, monkeypatch):
    from app.api.v1.endpoints import admin as admin_ep
    from app.modules.embeddings import service as embedding_service
    from app.modules.retrieval import reranker

    monkeypatch.setattr(embedding_service, "EMBEDDING_PROVIDER", "local")
    monkeypatch.setattr(routes, "_credential_configured", lambda provider: provider in {"groq", "deepgram"})
    monkeypatch.setattr(admin_ep, "_credential_configured", lambda provider: provider in {"groq", "deepgram"})

    admin_token, admin_id = register(client)
    with routes.SessionLocal() as db:
        user_row = db.get(routes.User, admin_id)
        assert user_row is not None
        user_row.role = "admin"
        db.commit()
    client.patch("/api/v1/users/me/consent", headers=auth(admin_token), json={"external_processing_consent": True})

    cfg = client.patch(
        "/api/v1/admin/llm/config",
        headers=auth(admin_token),
        json={"provider": "groq", "model": "openai/gpt-oss-20b", "enabled": True},
    )
    assert cfg.status_code == 200
    assert cfg.json()["data"]["provider"] == "groq"

    m1 = client.post(
        "/api/v1/memories",
        headers=auth(admin_token),
        json={
            "title": "Coffee machine maintenance",
            "content": "Schedule filter replacement for kitchen espresso bar.",
            "memory_type": "episodic",
        },
    ).json()["data"]
    m2 = client.post(
        "/api/v1/memories",
        headers=auth(admin_token),
        json={
            "title": "Production TLS Rotation Plan",
            "content": "Rotate ingress gateway certificates before Friday release.",
            "memory_type": "semantic",
        },
    ).json()["data"]
    assert m1["embedding_status"] == "indexed"
    assert m2["embedding_status"] == "indexed"

    monkeypatch.setattr(
        reranker,
        "generate_text",
        lambda *_args, **_kwargs: json.dumps({"ranked_ids": [m2["memory_id"], m1["memory_id"]]}),
    )
    search_res = client.post(
        "/api/v1/memories/search",
        headers=auth(admin_token),
        json={"query": "gateway release", "top_k": 5},
    )
    assert search_res.status_code == 200
    payload = search_res.json()["data"]
    assert payload["retrieval_mode"] == "hybrid_reranked"
    assert payload["results"][0]["memory_id"] == m2["memory_id"]


def test_agent_workflow_pause_approval_and_rejection(client, monkeypatch):
    from app.modules.agents import orchestrator as agent_orchestrator
    from app.modules.embeddings import service as embedding_service

    monkeypatch.setattr(embedding_service, "EMBEDDING_PROVIDER", "local")
    monkeypatch.setattr(routes, "_credential_configured", lambda provider: provider == "groq")

    token, _user = register(client)
    client.patch("/api/v1/users/me/consent", headers=auth(token), json={"external_processing_consent": True})

    tools_res = client.get("/api/v1/agent/tools", headers=auth(token))
    assert tools_res.status_code == 200
    tool_names = {entry["name"] for entry in tools_res.json()["data"]["tools"]}
    assert {"search_memories", "create_memory", "delete_memory"} <= tool_names

    approve_turns = iter(
        [
            json.dumps({"action": "tool_call", "tool": "search_memories", "arguments": {"query": "security", "top_k": 3}}),
            json.dumps(
                {
                    "action": "tool_call",
                    "tool": "create_memory",
                    "arguments": {
                        "title": "Approved Agent Note",
                        "content": "Created after explicit human approval.",
                        "memory_type": "task",
                        "topics": ["security"],
                    },
                    "reason": "Persist action item requested by user.",
                }
            ),
        ]
    )
    monkeypatch.setattr(agent_orchestrator, "generate_text", lambda *_args, **_kwargs: next(approve_turns))

    run1 = client.post("/api/v1/agent/runs", headers=auth(token), json={"task": "Find security notes and save an action item"})
    assert run1.status_code == 202
    run1_id = run1.json()["data"]["agent_run_id"]

    status1 = client.get(f"/api/v1/agent/runs/{run1_id}", headers=auth(token)).json()["data"]
    assert status1["status"] == "awaiting_approval"
    assert status1["approval_status"] == "pending"
    assert status1["pending_action"]["tool"] == "create_memory"
    assert status1["tools_used"][0]["tool"] == "search_memories"

    approved = client.post(
        f"/api/v1/agent/runs/{run1_id}/approval",
        headers=auth(token),
        json={"decision": "approve"},
    )
    assert approved.status_code == 200
    assert approved.json()["data"]["approval_status"] == "approved"
    assert approved.json()["data"]["status"] == "completed"

    listed = client.get("/api/v1/memories", headers=auth(token)).json()["data"]["items"]
    assert any(item["title"] == "Approved Agent Note" for item in listed)

    reject_turns = iter(
        [
            json.dumps(
                {
                    "action": "tool_call",
                    "tool": "delete_memory",
                    "arguments": {"memory_id": listed[0]["memory_id"]},
                    "reason": "Delete memory test",
                }
            )
        ]
    )
    monkeypatch.setattr(agent_orchestrator, "generate_text", lambda *_args, **_kwargs: next(reject_turns))
    run2 = client.post("/api/v1/agent/runs", headers=auth(token), json={"task": "Delete that note"})
    run2_id = run2.json()["data"]["agent_run_id"]
    rejected = client.post(
        f"/api/v1/agent/runs/{run2_id}/approval",
        headers=auth(token),
        json={"decision": "reject"},
    )
    assert rejected.status_code == 200
    assert rejected.json()["data"]["approval_status"] == "rejected"
    listed_after = client.get("/api/v1/memories", headers=auth(token)).json()["data"]["items"]
    assert len(listed_after) == 1


def test_multiturn_qa_contextualization_and_transcript_fallback(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    token, user_id = register(client)
    headers = auth(token)
    client.patch(
        "/api/v1/users/me/consent",
        headers=headers,
        json={"external_processing_consent": True},
    )
    with SessionLocal() as db:
        rec = Recording(
            user_id=user_id,
            title="Q3 Infra Sync",
            audio_metadata={"speaker_names": {"speaker_1": "Priya"}},
        )
        db.add(rec)
        db.flush()
        tr = Transcript(
            user_id=user_id,
            recording_id=rec.id,
            full_text="Priya noted that the Redis cluster failover test runs Tuesday at 4pm.",
            segments=[
                {
                    "segment_id": "0",
                    "speaker_id": "speaker_1",
                    "start_time": 12.0,
                    "end_time": 18.0,
                    "text": "The Redis cluster failover test runs Tuesday at 4pm.",
                }
            ],
        )
        db.add(tr)
        db.flush()
        mem = Memory(
            user_id=user_id,
            recording_id=rec.id,
            transcript_id=tr.id,
            title="Q3 Infra Plan",
            content="Migrate staging database to pgvector before Friday.",
            summary="Migrate staging DB to pgvector.",
            memory_type="task",
            decisions=["Approve pgvector migration"],
            action_items=["Priya to run staging migration by Friday"],
        )
        db.add(mem)
        db.commit()
        mem_id = mem.id

    conv = client.post(
        "/api/v1/conversations",
        headers=headers,
        json={"title": "Infra follow-up"},
    ).json()["data"]

    # Natural-language stopword-heavy query still finds the memory
    search = client.post(
        "/api/v1/memories/search",
        headers=headers,
        json={"query": "what did we decide about the pgvector migration?"},
    ).json()["data"]
    assert search["results"][0]["memory_id"] == mem_id

    captured_systems: list[str] = []

    def fake_generate(messages, system=None, *_args, **_kwargs):
        if system and "Rewrite the user's latest question" in system:
            return "Redis cluster failover test timing"
        captured_systems.append(system or "")
        cited = [mem_id] if mem_id in (system or "") else []
        return json.dumps(
            {
                "answer": "The pgvector migration is due Friday, and the Redis failover test runs Tuesday at 4pm.",
                "source_memory_ids": cited,
            }
        )

    monkeypatch.setattr(routes, "embed_text", lambda _text: None)
    monkeypatch.setattr(handlers, "generate_text", fake_generate)
    monkeypatch.setattr(handlers, "_credential_configured", lambda _p: True)

    turn1 = client.post(
        f"/api/v1/conversations/{conv['conversation_id']}/messages",
        headers=headers,
        json={"message": "What is the pgvector migration plan?"},
    )
    assert turn1.status_code == 202
    assert "Approve pgvector migration" in captured_systems[-1]
    assert 'recording="Q3 Infra Sync"' in captured_systems[-1]

    turn2 = client.post(
        f"/api/v1/conversations/{conv['conversation_id']}/messages",
        headers=headers,
        json={"message": "And when is that failover test?"},
    )
    assert turn2.status_code == 202
    job2 = client.get(f"/api/v1/jobs/{turn2.json()['data']['job_id']}", headers=headers).json()["data"]
    assert job2["status"] == "completed"
    assert "Supplemental transcript excerpts" in captured_systems[-1]
    assert "speaker=Priya" in captured_systems[-1]
    assert "Tuesday at 4pm" in captured_systems[-1]


def test_note_and_document_ingestion_search_and_usage(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    token, _user_id = register(client)
    headers = auth(token)

    # Local-only note ingestion (no external AI consent required)
    direct = client.post(
        "/api/v1/sources/ingest",
        headers=headers,
        json={
            "title": "Architecture Spec Notes",
            "content": "We agreed to deploy pgvector with 1536 dimensions.\n\nRedis handles rate limiting.",
            "source_type": "note",
            "extract_memories": False,
        },
    )
    assert direct.status_code == 201
    direct_data = direct.json()["data"]
    assert direct_data["status"] == "completed"
    assert len(direct_data["memory_ids"]) == 1

    search = client.post(
        "/api/v1/memories/search",
        headers=headers,
        json={"query": "pgvector rate limiting"},
    ).json()["data"]
    assert search["results"][0]["memory_id"] == direct_data["memory_ids"][0]

    # Document upload with AI extraction enabled
    client.patch(
        "/api/v1/users/me/consent",
        headers=headers,
        json={"external_processing_consent": True},
    )
    monkeypatch.setattr(
        handlers,
        "extract_memories",
        lambda _text, _p, _m, _segs, **_kw: {
            "summary": "Markdown release notes.",
            "memories": [
                {
                    "title": "Release Checklist",
                    "content": "Verify Alembic migrations before tagging v1.2.",
                    "summary": "Verify Alembic migrations before release.",
                    "memory_type": "task",
                    "topics": ["release"],
                    "entities": ["Alembic"],
                    "decisions": ["Run alembic upgrade head"],
                    "action_items": ["Run alembic upgrade head"],
                    "source_segment_ids": ["0"],
                }
            ],
        },
    )
    uploaded = client.post(
        "/api/v1/sources/upload",
        headers=headers,
        files={"file": ("release.md", io.BytesIO(b"# Release\nRun alembic upgrade head before deploy."), "text/markdown")},
        data={"extract_memories": "true", "template": "executive"},
    )
    assert uploaded.status_code == 202
    job = client.get(f"/api/v1/jobs/{uploaded.json()['data']['job_id']}", headers=headers).json()["data"]
    assert job["status"] == "completed"
    assert len(job["result"]["memory_ids"]) == 1

    usage = client.get("/api/v1/users/me/usage", headers=headers)
    assert usage.status_code == 200
    assert usage.json()["data"]["total_calls"] >= 1


def test_storage_encryption_at_rest_and_transparent_decryption(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    from app.core import storage as storage_mod

    monkeypatch.setattr(storage_mod, "STORAGE_ENCRYPTION_ENABLED", True)

    token, _user_id = register(client)
    headers = auth(token)
    rec = client.post(
        "/api/v1/recordings",
        headers=headers,
        json={"title": "Encrypted audio", "source_type": "upload"},
    ).json()["data"]
    wav_bytes = make_wav_bytes()
    put_res = client.put(
        f"/api/v1/recordings/{rec['recording_id']}/audio",
        headers=headers,
        files={"file": ("enc.wav", io.BytesIO(wav_bytes), "audio/wav")},
    )
    assert put_res.status_code == 200

    with SessionLocal() as db:
        row = db.get(Recording, rec["recording_id"])
        assert row is not None and row.audio_path is not None
        disk_bytes = open(row.audio_path, "rb").read()
        assert disk_bytes.startswith(b"MEMOENC1")
        assert disk_bytes != wav_bytes
        with storage_mod.decrypted_file_path(routes.Path(row.audio_path)) as dec_path:
            assert dec_path.read_bytes() == wav_bytes

    dl = client.get(f"/api/v1/recordings/{rec['recording_id']}/audio", headers=headers)
    assert dl.status_code == 200
    assert dl.content == wav_bytes

    export_res = client.post("/api/v1/exports", headers=headers).json()["data"]
    export_status = client.get(f"/api/v1/exports/{export_res['export_id']}", headers=headers).json()["data"]
    assert export_status["status"] == "completed"
    export_disk = (routes.EXPORT_DIR / f"{export_res['export_id']}.zip").read_bytes()
    assert export_disk.startswith(b"MEMOENC1")

    archive = client.get(export_status["download_url"], headers=headers)
    assert archive.status_code == 200
    with zipfile.ZipFile(io.BytesIO(archive.content)) as zipped:
        assert "user-data.json" in zipped.namelist()


def test_admin_mcp_server_discovery_execution_and_dead_letter_requeue(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
):
    from http.server import ThreadingHTTPServer
    import threading
    from scripts.mcp_workspace_server import MCPRequestHandler
    from app.modules.agents import orchestrator as agent_orchestrator

    server = ThreadingHTTPServer(("127.0.0.1", 0), MCPRequestHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        admin_token, admin_id = register(client)
        with SessionLocal() as db:
            admin_user = db.get(routes.User, admin_id)
            assert admin_user is not None
            admin_user.role = "admin"
            db.commit()
        headers = auth(admin_token)
        client.patch("/api/v1/users/me/consent", headers=headers, json={"external_processing_consent": True})

        mcp_url = f"http://127.0.0.1:{port}"
        discovered = client.post("/api/v1/admin/mcp/servers/test", headers=headers, json={"url": mcp_url})
        assert discovered.status_code == 200
        tool_names = {t["name"] for t in discovered.json()["data"]["tools"]}
        assert "workspace_datetime" in tool_names

        saved = client.put(
            "/api/v1/admin/mcp/servers",
            headers=headers,
            json={
                "servers": [
                    {
                        "name": "workspace",
                        "url": mcp_url,
                        "allowed_tools": ["workspace_datetime"],
                        "sensitive": False,
                    }
                ]
            },
        )
        assert saved.status_code == 200

        catalog = client.get("/api/v1/agent/tools", headers=headers).json()["data"]["tools"]
        assert any(t["name"] == "mcp:workspace:workspace_datetime" for t in catalog)

        turns = iter(
            [
                json.dumps({"kind": "step", "name": "mcp:workspace:workspace_datetime", "params": {}}),
                json.dumps({"kind": "reply", "answer": "Retrieved current workspace time."}),
            ]
        )
        monkeypatch.setattr(agent_orchestrator, "generate_text", lambda *_args, **_kwargs: next(turns))
        monkeypatch.setattr(routes, "_credential_configured", lambda _p: True)

        run_res = client.post("/api/v1/agent/runs", headers=headers, json={"task": "What time is it in workspace?"})
        assert run_res.status_code == 202
        run_status = client.get(f"/api/v1/agent/runs/{run_res.json()['data']['agent_run_id']}", headers=headers).json()["data"]
        assert run_status["status"] == "completed"
        assert run_status["tools_used"][0]["tool"] == "mcp:workspace:workspace_datetime"

        # Dead-letter failed job listing & requeue
        with SessionLocal() as db:
            failed_job = Job(
                user_id=admin_id,
                job_type="memory_deletion",
                status="failed",
                retry_count=3,
                request_data={"memory_id": "nonexistent"},
                error_code="DATA_DELETION_FAILED",
                error_message="Simulated failure",
            )
            db.add(failed_job)
            db.commit()
            failed_job_id = failed_job.id

        failed_list = client.get("/api/v1/admin/jobs/failed", headers=headers).json()["data"]["items"]
        assert any(j["job_id"] == failed_job_id for j in failed_list)

        requeued = client.post(f"/api/v1/admin/jobs/{failed_job_id}/requeue", headers=headers)
        assert requeued.status_code == 202
        assert requeued.json()["data"]["status"] == "completed"

        admin_usage = client.get("/api/v1/admin/usage", headers=headers)
        assert admin_usage.status_code == 200
        health_ready = client.get("/api/v1/health/ready").json()
        assert health_ready["status"] == "ready"
        assert health_ready["storage_encryption"] is True
    finally:
        server.shutdown()
        server.server_close()


def test_generate_recording_mom_persists_structured_minutes(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    token, user_id = register(client)
    headers = auth(token)
    client.patch("/api/v1/users/me/consent", headers=headers, json={"external_processing_consent": True})

    with SessionLocal() as db:
        rec = Recording(
            user_id=user_id,
            title="Design Sync",
            status="completed",
            audio_metadata={"speaker_names": {"speaker_1": "Asha"}},
        )
        db.add(rec)
        db.flush()
        db.add(
            Transcript(
                user_id=user_id,
                recording_id=rec.id,
                full_text="Asha confirmed the new MoM tab launches today.",
                segments=[
                    {"segment_id": "0", "speaker_id": "speaker_1", "start_time": 0.0, "end_time": 3.0, "text": "Asha confirmed the new MoM tab launches today."}
                ],
            )
        )
        db.commit()
        rec_id = rec.id

    res = client.post(f"/api/v1/recordings/{rec_id}/mom", headers=headers)
    assert res.status_code == 200
    mom = res.json()["data"]["audio_metadata"]["mom"]
    assert mom["title"] == "Design Sync"
    assert "Asha" in mom["participants"]
    assert mom["summary"]


def test_user_custom_llm_api_key_selection_and_encryption(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    from app.infrastructure.database.models import SystemSetting
    from app.modules.llm_providers.base import get_provider_api_key

    token, user_id = register(client)
    headers = auth(token)
    client.patch("/api/v1/users/me/consent", headers=headers, json={"external_processing_consent": True})

    initial = client.get("/api/v1/users/me/llm/providers", headers=headers)
    assert initial.status_code == 200
    assert len(initial.json()["data"]) == 4

    # Enabling a provider without any user or server key fails cleanly
    missing = client.patch(
        "/api/v1/users/me/llm/config",
        headers=headers,
        json={"provider": "google", "model": "gemini-2.5-flash", "enabled": True},
    )
    assert missing.status_code == 409

    # Save user-supplied Google Gemini API key
    user_secret = "AIzaSyExampleKey5678"
    saved = client.patch(
        "/api/v1/users/me/llm/config",
        headers=headers,
        json={"provider": "google", "model": "gemini-2.5-flash", "api_key": user_secret, "enabled": True},
    )
    assert saved.status_code == 200
    assert user_secret not in saved.text
    google_item = next(item for item in saved.json()["data"] if item["provider"] == "google")
    assert google_item["selected"] is True
    assert google_item["enabled"] is True
    assert google_item["configured"] is True
    assert google_item["user_key_configured"] is True
    assert google_item["key_hint"] == "••••5678"

    # Key is encrypted at rest in SystemSetting
    with SessionLocal() as db:
        row = db.get(SystemSetting, f"user_llm:{user_id}")
        assert row is not None
        enc_val = row.value["encrypted_keys"]["google"]
        assert enc_val.startswith("MEMOKEY1:")
        assert user_secret not in enc_val

    caps = client.get("/api/v1/recordings/capabilities", headers=headers)
    assert caps.status_code == 200
    assert caps.json()["data"]["llm_configured"] is True

    # Chat job executes with user's provider, model, and decrypted context-scoped key
    observed: dict[str, str] = {}
    conv = client.post("/api/v1/conversations", headers=headers, json={"title": "Key check"}).json()["data"]
    mem = client.post(
        "/api/v1/memories",
        headers=headers,
        json={"title": "Launch note", "content": "Gemini key verified.", "memory_type": "semantic"},
    ).json()["data"]

    def fake_generate(_messages, system=None, provider=None, model=None):
        observed["provider"] = provider or ""
        observed["model"] = model or ""
        observed["key"] = get_provider_api_key("google", "")
        return json.dumps({"answer": "Verified with user key.", "source_memory_ids": [mem["memory_id"]]})

    monkeypatch.setattr(handlers, "generate_text", fake_generate)
    turn = client.post(
        f"/api/v1/conversations/{conv['conversation_id']}/messages",
        headers=headers,
        json={"message": "What does launch note say?"},
    )
    assert turn.status_code == 202
    assert observed == {"provider": "google", "model": "gemini-2.5-flash", "key": user_secret}

    removed = client.delete("/api/v1/users/me/llm/keys/google", headers=headers)
    assert removed.status_code == 200
    google_after = next(item for item in removed.json()["data"] if item["provider"] == "google")
    assert google_after["user_key_configured"] is False
    assert google_after["key_hint"] is None


def test_user_custom_stt_provider_and_api_key(client: TestClient):
    from app.infrastructure.database.models import SystemSetting

    token, user_id = register(client)
    headers = auth(token)

    initial = client.get("/api/v1/users/me/stt/providers", headers=headers)
    assert initial.status_code == 200
    assert [item["provider"] for item in initial.json()["data"]] == ["deepgram", "groq", "openai"]

    # Selecting without key returns 409
    missing = client.patch(
        "/api/v1/users/me/stt/config",
        headers=headers,
        json={"provider": "groq", "model": "whisper-large-v3-turbo"},
    )
    assert missing.status_code == 409

    # Save encrypted user Groq STT key
    stt_secret = "gsk_user_stt_key_9012"
    saved = client.patch(
        "/api/v1/users/me/stt/config",
        headers=headers,
        json={"provider": "groq", "model": "whisper-large-v3-turbo", "api_key": stt_secret},
    )
    assert saved.status_code == 200
    assert stt_secret not in saved.text
    groq_item = next(item for item in saved.json()["data"] if item["provider"] == "groq")
    assert groq_item["selected"] is True
    assert groq_item["configured"] is True
    assert groq_item["user_key_configured"] is True
    assert groq_item["key_hint"] == "••••9012"

    with SessionLocal() as db:
        row = db.get(SystemSetting, f"user_stt:{user_id}")
        assert row is not None
        enc_val = row.value["encrypted_keys"]["groq"]
        assert enc_val.startswith("MEMOKEY1:")
        assert stt_secret not in enc_val

    caps = client.get("/api/v1/recordings/capabilities", headers=headers)
    assert caps.status_code == 200
    assert caps.json()["data"]["asr_provider"] == "groq"
    assert caps.json()["data"]["asr_configured"] is True
    assert caps.json()["data"]["asr_model"] == "whisper-large-v3-turbo"

    removed = client.delete("/api/v1/users/me/stt/keys/groq", headers=headers)
    assert removed.status_code == 200
    groq_after = next(item for item in removed.json()["data"] if item["provider"] == "groq")
    assert groq_after["user_key_configured"] is False
    assert groq_after["key_hint"] is None


def test_delete_recording_removes_recording_transcript_and_memories(client: TestClient):
    token, _user_id = register(client)
    headers = auth(token)

    ingested = client.post(
        "/api/v1/sources/ingest",
        headers=headers,
        json={
            "title": "Persistent Note",
            "content": "This transcript stays until explicitly deleted.",
            "source_type": "meeting_notes",
            "extract_memories": False,
        },
    )
    assert ingested.status_code in {200, 201, 202}
    rec_id = ingested.json()["data"]["recording_id"]

    assert client.get(f"/api/v1/recordings/{rec_id}", headers=headers).status_code == 200
    assert client.get(f"/api/v1/recordings/{rec_id}/transcript", headers=headers).status_code == 200

    deleted = client.delete(f"/api/v1/recordings/{rec_id}", headers=headers)
    assert deleted.status_code == 200
    assert deleted.json()["data"]["deleted"] is True
    assert client.get(f"/api/v1/recordings/{rec_id}", headers=headers).status_code == 404
    assert client.get(f"/api/v1/recordings/{rec_id}/transcript", headers=headers).status_code == 404



