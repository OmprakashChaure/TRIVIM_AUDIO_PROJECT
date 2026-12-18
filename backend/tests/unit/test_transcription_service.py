import wave

import httpx

from app.modules.transcription import service


def test_transcription_sends_preprocessed_wav_and_normalizes_segments(tmp_path, monkeypatch):
    source = tmp_path / "source.mp3"
    source.write_bytes(b"source")
    monkeypatch.setattr(service, "OPENAI_API_KEY", "test-key")

    def fake_preprocess(_source, destination):
        with wave.open(str(destination), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16_000)
            audio.writeframes(b"\x01\x00" * 480)

    def fake_post(_client, url, headers, data, files):
        filename, audio, content_type = files["file"]
        assert filename == "prepared.wav"
        assert content_type == "audio/wav"
        assert audio.read(4) == b"RIFF"
        assert headers["Authorization"] == "Bearer test-key"
        assert data["timestamp_granularities[]"] == "segment"
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "text": "The meeting is Friday.",
                "language": "en",
                "duration": 0.03,
                "segments": [{"text": "The meeting is Friday.", "start": 0.0, "end": 0.03}],
            },
        )

    monkeypatch.setattr(service, "preprocess_audio", fake_preprocess)
    monkeypatch.setattr(service, "post_with_retries", fake_post)

    result = service.transcribe_audio(source, "audio/mpeg")

    assert result["language"] == "en"
    assert result["segments"][0]["start_time"] == 0.0
    assert result["segments"][0]["end_time"] == 0.03


def test_deepgram_nova3_multilingual_and_diarization_normalizes_speakers(tmp_path, monkeypatch):
    source = tmp_path / "meeting.webm"
    source.write_bytes(b"source")
    monkeypatch.setattr(service, "ASR_PROVIDER", "deepgram")
    monkeypatch.setattr(service, "DEEPGRAM_API_KEY", "dg-test-key")
    monkeypatch.setattr(service, "DEEPGRAM_MODEL", "nova-3")
    monkeypatch.setattr(service, "DEEPGRAM_LANGUAGE", "multi")
    monkeypatch.setattr(service, "DEEPGRAM_SMART_FORMAT", True)

    def fake_preprocess(_source, destination):
        with wave.open(str(destination), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16_000)
            audio.writeframes(b"\x01\x00" * 480)

    def fake_post(_client, url, params=None, headers=None, content=None, **_kwargs):
        assert url == service.DEEPGRAM_LISTEN_URL
        param_map = dict(params)
        assert param_map["model"] == "nova-3"
        assert param_map["language"] == "multi"
        assert param_map["smart_format"] == "true"
        assert param_map["diarize"] == "true"
        assert param_map["utterances"] == "true"
        assert headers["Authorization"] == "Token dg-test-key"
        assert headers["Content-Type"] == "audio/wav"
        assert isinstance(content, bytes) and content[:4] == b"RIFF"
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "metadata": {"duration": 14.5},
                "results": {
                    "channels": [
                        {
                            "detected_language": "hi",
                            "alternatives": [
                                {
                                    "transcript": "Namaste, how is the project going? All good.",
                                    "confidence": 0.96,
                                    "languages": ["hi", "en"],
                                }
                            ],
                        }
                    ],
                    "utterances": [
                        {
                            "start": 0.2,
                            "end": 3.8,
                            "confidence": 0.97,
                            "transcript": "Namaste, how is the project going?",
                            "speaker": 0,
                        },
                        {
                            "start": 4.1,
                            "end": 6.4,
                            "confidence": 0.95,
                            "transcript": "All good.",
                            "speaker": 1,
                        },
                    ],
                },
            },
        )

    monkeypatch.setattr(service, "preprocess_audio", fake_preprocess)
    monkeypatch.setattr(service, "post_with_retries", fake_post)

    result = service.transcribe_audio(source, "audio/webm", enable_diarization=True)

    assert result["language"] == "hi"
    assert result["duration_seconds"] == 14.5
    assert len(result["segments"]) == 2
    assert result["segments"][0]["speaker_id"] == "speaker_1"
    assert result["segments"][1]["speaker_id"] == "speaker_2"
    assert result["segments"][0]["confidence"] == 0.97


def test_deepgram_forwards_custom_language_and_keyterms(tmp_path, monkeypatch):
    source = tmp_path / "meeting.wav"
    source.write_bytes(b"source")
    monkeypatch.setattr(service, "ASR_PROVIDER", "deepgram")
    monkeypatch.setattr(service, "DEEPGRAM_API_KEY", "dg-test-key")
    monkeypatch.setattr(service, "DEEPGRAM_MODEL", "nova-3")

    def fake_preprocess(_source, destination):
        with wave.open(str(destination), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16_000)
            audio.writeframes(b"\x01\x00" * 480)

    def fake_post(_client, url, params=None, **_kwargs):
        assert ("language", "en-IN") in params
        assert ("keyterm", "Trivim") in params
        assert ("keyterm", "Priya") in params
        return httpx.Response(
            200,
            request=httpx.Request("POST", url),
            json={
                "metadata": {"duration": 2.0},
                "results": {
                    "channels": [
                        {
                            "detected_language": "en-IN",
                            "alternatives": [{"transcript": "Priya reviewed Trivim launch."}],
                        }
                    ],
                    "utterances": [
                        {"start": 0.0, "end": 2.0, "transcript": "Priya reviewed Trivim launch.", "speaker": 0}
                    ],
                },
            },
        )

    monkeypatch.setattr(service, "preprocess_audio", fake_preprocess)
    monkeypatch.setattr(service, "post_with_retries", fake_post)

    result = service.transcribe_audio(
        source,
        "audio/wav",
        enable_diarization=True,
        language="en-IN",
        keyterms=["Trivim", "Priya"],
    )
    assert result["language"] == "en-IN"
    assert result["segments"][0]["text"] == "Priya reviewed Trivim launch."


