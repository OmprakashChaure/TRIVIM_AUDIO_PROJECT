from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Any

import httpx

from ...core.config import (
    ASR_PROVIDER,
    DEEPGRAM_API_KEY,
    DEEPGRAM_LANGUAGE,
    DEEPGRAM_MODEL,
    DEEPGRAM_SMART_FORMAT,
    GROQ_API_KEY,
    OPENAI_API_KEY,
    OPENAI_DIARIZATION_MODEL,
    OPENAI_TRANSCRIPTION_MODEL,
)
from ...core.storage import decrypted_file_path
from ..llm_providers.base import (
    ProviderFailure,
    get_provider_api_key,
    get_stt_provider_override,
    json_response,
    post_with_retries,
    provider_error,
    required_text,
)
from .audio_preprocessing import preprocess_audio

DEEPGRAM_LISTEN_URL = "https://api.deepgram.com/v1/listen"
OPENAI_TRANSCRIPTIONS_URL = "https://api.openai.com/v1/audio/transcriptions"
GROQ_TRANSCRIPTIONS_URL = "https://api.groq.com/openai/v1/audio/transcriptions"
GROQ_TRANSCRIPTION_MODEL = "whisper-large-v3-turbo"


def resolved_asr_provider() -> str:
    """Resolve the active ASR backend without exposing provider credentials."""
    override_provider, _override_model = get_stt_provider_override()
    if override_provider in {"deepgram", "openai", "groq"}:
        return override_provider
    if ASR_PROVIDER in {"deepgram", "openai", "groq"}:
        return ASR_PROVIDER
    if DEEPGRAM_API_KEY:
        return "deepgram"
    if OPENAI_API_KEY:
        return "openai"
    return "unconfigured"


def _format_speaker_id(raw_speaker: Any, enable_diarization: bool) -> str | None:
    if not enable_diarization or raw_speaker is None:
        return None
    if isinstance(raw_speaker, int):
        return f"speaker_{raw_speaker + 1}"
    if isinstance(raw_speaker, str):
        stripped = raw_speaker.strip()
        if not stripped:
            return None
        if stripped.isdigit():
            return f"speaker_{int(stripped) + 1}"
        return stripped
    return None


def _transcribe_with_deepgram(
    prepared_path: Path,
    enable_diarization: bool,
    language: str | None = None,
    keyterms: list[str] | None = None,
    model_override: str | None = None,
) -> dict[str, Any]:
    api_key = get_provider_api_key("deepgram", DEEPGRAM_API_KEY)
    if not api_key:
        raise ProviderFailure("ASR_PROCESSING_FAILED", "Set a Deepgram API key to enable Deepgram transcription.")
    selected_model = (model_override or DEEPGRAM_MODEL).strip() or DEEPGRAM_MODEL
    selected_language = (language or DEEPGRAM_LANGUAGE).strip() or "multi"
    params: list[tuple[str, str]] = [
        ("model", selected_model),
        ("language", selected_language),
        ("punctuate", "true"),
        ("utterances", "true"),
    ]
    if DEEPGRAM_SMART_FORMAT:
        params.append(("smart_format", "true"))
    if enable_diarization:
        params.append(("diarize", "true"))
    if keyterms and "nova-3" in selected_model:
        for term in keyterms[:30]:
            cleaned = term.strip()
            if cleaned:
                params.append(("keyterm", cleaned[:80]))

    audio_bytes = prepared_path.read_bytes()
    with httpx.Client(timeout=httpx.Timeout(300.0, connect=15.0)) as client:
        response = post_with_retries(
            client,
            DEEPGRAM_LISTEN_URL,
            params=params,
            headers={
                "Authorization": f"Token {api_key}",
                "Content-Type": "audio/wav",
            },
            content=audio_bytes,
        )
    if response.status_code in {401, 403}:
        raise ProviderFailure("ASR_PROCESSING_FAILED", "Deepgram rejected the configured API credentials.")
    if not response.is_success:
        raise provider_error(response)

    data = json_response(response)
    results = data.get("results")
    if not isinstance(results, dict):
        raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The Deepgram response did not contain transcription results.")
    channels = results.get("channels")
    if not isinstance(channels, list) or not channels or not isinstance(channels[0], dict):
        raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The Deepgram response did not contain channel data.")
    channel = channels[0]
    alternatives = channel.get("alternatives")
    if not isinstance(alternatives, list) or not alternatives or not isinstance(alternatives[0], dict):
        raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The Deepgram response did not contain transcript alternatives.")
    alternative = alternatives[0]

    segments: list[dict[str, Any]] = []
    utterances = results.get("utterances")
    if isinstance(utterances, list) and utterances:
        try:
            for item in utterances:
                if not isinstance(item, dict):
                    raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "Deepgram returned an invalid utterance object.")
                text = str(item.get("transcript", "")).strip()
                if not text:
                    continue
                start_time = float(item.get("start", 0.0))
                end_time = float(item.get("end", start_time))
                confidence = item.get("confidence")
                segments.append(
                    {
                        "segment_id": str(len(segments)),
                        "text": text,
                        "start_time": start_time,
                        "end_time": max(start_time, end_time),
                        "speaker_id": _format_speaker_id(item.get("speaker"), enable_diarization),
                        "confidence": float(confidence) if isinstance(confidence, (int, float)) else None,
                    }
                )
        except (TypeError, ValueError) as error:
            raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "Deepgram returned invalid utterance timing.") from error

    transcript_raw = alternative.get("transcript")
    transcript_text = transcript_raw.strip() if isinstance(transcript_raw, str) else ""
    if not transcript_text and segments:
        transcript_text = " ".join(segment["text"] for segment in segments)
    if not transcript_text:
        raise ProviderFailure(
            "ASR_NO_SPEECH_DETECTED",
            "No spoken words were detected in this audio file. Check the recording volume or audio track and try again.",
        )

    metadata = data.get("metadata") if isinstance(data.get("metadata"), dict) else {}
    duration = metadata.get("duration")
    duration_seconds = float(duration) if isinstance(duration, (int, float)) and duration >= 0 else None

    if not segments:
        paragraphs = alternative.get("paragraphs") if isinstance(alternative.get("paragraphs"), dict) else {}
        para_list = paragraphs.get("paragraphs") if isinstance(paragraphs.get("paragraphs"), list) else []
        for para in para_list:
            if not isinstance(para, dict):
                continue
            speaker_id = _format_speaker_id(para.get("speaker"), enable_diarization)
            sentences = para.get("sentences") if isinstance(para.get("sentences"), list) else []
            for sentence in sentences:
                if not isinstance(sentence, dict):
                    continue
                text = str(sentence.get("text", "")).strip()
                if not text:
                    continue
                start_time = float(sentence.get("start", 0.0))
                end_time = float(sentence.get("end", start_time))
                segments.append(
                    {
                        "segment_id": str(len(segments)),
                        "text": text,
                        "start_time": start_time,
                        "end_time": max(start_time, end_time),
                        "speaker_id": speaker_id,
                        "confidence": None,
                    }
                )

    if not segments:
        alt_confidence = alternative.get("confidence")
        segments.append(
            {
                "segment_id": "0",
                "text": transcript_text,
                "start_time": 0.0,
                "end_time": duration_seconds or 0.0,
                "speaker_id": None,
                "confidence": float(alt_confidence) if isinstance(alt_confidence, (int, float)) else None,
            }
        )

    detected_language = channel.get("detected_language")
    if not isinstance(detected_language, str) or not detected_language.strip():
        languages = alternative.get("languages")
        if isinstance(languages, list) and languages and isinstance(languages[0], str):
            detected_language = languages[0]
        else:
            detected_language = DEEPGRAM_LANGUAGE

    return {
        "text": transcript_text,
        "language": detected_language,
        "segments": segments,
        "duration_seconds": duration_seconds,
    }


def _transcribe_openai_compatible(
    url: str,
    api_key: str,
    model: str,
    prepared_path: Path,
    enable_diarization: bool,
    supports_diarized_json: bool = False,
    language: str | None = None,
    keyterms: list[str] | None = None,
) -> dict[str, Any]:
    response_format = "diarized_json" if (enable_diarization and supports_diarized_json) else "verbose_json"
    transcription_data: dict[str, str] = {"model": model, "response_format": response_format}
    if response_format == "diarized_json":
        transcription_data["chunking_strategy"] = "auto"
    else:
        transcription_data["timestamp_granularities[]"] = "segment"
    if language and language.strip() and language.strip().lower() != "multi":
        transcription_data["language"] = language.strip().split("-", 1)[0].lower()
    if keyterms:
        cleaned_terms = [term.strip() for term in keyterms[:20] if term.strip()]
        if cleaned_terms:
            transcription_data["prompt"] = ", ".join(cleaned_terms)[:220]
    with prepared_path.open("rb") as audio_file, httpx.Client(
        timeout=httpx.Timeout(300.0, connect=15.0)
    ) as client:
        response = post_with_retries(
            client,
            url,
            headers={"Authorization": f"Bearer {api_key}"},
            data=transcription_data,
            files={"file": (prepared_path.name, audio_file, "audio/wav")},
        )
    if not response.is_success:
        raise provider_error(response)
    data = json_response(response)
    transcript_text = data.get("text").strip() if isinstance(data.get("text"), str) else ""
    if not transcript_text:
        raise ProviderFailure(
            "ASR_NO_SPEECH_DETECTED",
            "No spoken words were detected in this audio file. Check the recording volume or audio track and try again.",
        )
    raw_segments = data.get("segments", data.get("utterances", []))
    if not isinstance(raw_segments, list):
        raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The transcription provider returned invalid segments.")
    segments: list[dict[str, Any]] = []
    try:
        for index, segment in enumerate(raw_segments):
            if not isinstance(segment, dict):
                raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The transcription provider returned an invalid segment.")
            segments.append(
                {
                    "segment_id": str(index),
                    "text": str(segment.get("text", "")).strip(),
                    "start_time": float(segment.get("start", 0)),
                    "end_time": float(segment.get("end", 0)),
                    "speaker_id": segment.get("speaker_id"),
                }
            )
    except (TypeError, ValueError) as error:
        raise ProviderFailure("INVALID_PROVIDER_RESPONSE", "The transcription provider returned invalid segment timing.") from error
    duration = data.get("duration")
    return {
        "text": transcript_text,
        "language": data.get("language"),
        "segments": segments,
        "duration_seconds": float(duration) if isinstance(duration, (int, float)) and duration >= 0 else None,
    }


def _transcribe_with_openai(
    prepared_path: Path,
    enable_diarization: bool,
    language: str | None = None,
    keyterms: list[str] | None = None,
    model_override: str | None = None,
) -> dict[str, Any]:
    api_key = get_provider_api_key("openai", OPENAI_API_KEY)
    if not api_key:
        raise ProviderFailure("ASR_PROCESSING_FAILED", "Set an OpenAI API key to enable OpenAI transcription.")
    default_model = OPENAI_DIARIZATION_MODEL if enable_diarization else OPENAI_TRANSCRIPTION_MODEL
    model = (model_override or "").strip() or default_model
    supports_diarized = "diarize" in model
    return _transcribe_openai_compatible(
        OPENAI_TRANSCRIPTIONS_URL,
        api_key,
        model,
        prepared_path,
        enable_diarization,
        supports_diarized_json=supports_diarized,
        language=language,
        keyterms=keyterms,
    )


def _transcribe_with_groq(
    prepared_path: Path,
    enable_diarization: bool,
    language: str | None = None,
    keyterms: list[str] | None = None,
    model_override: str | None = None,
) -> dict[str, Any]:
    api_key = get_provider_api_key("groq", GROQ_API_KEY)
    if not api_key:
        raise ProviderFailure("ASR_PROCESSING_FAILED", "Set a Groq API key to enable Groq Whisper transcription.")
    model = (model_override or "").strip() or GROQ_TRANSCRIPTION_MODEL
    return _transcribe_openai_compatible(
        GROQ_TRANSCRIPTIONS_URL,
        api_key,
        model,
        prepared_path,
        enable_diarization=False,
        supports_diarized_json=False,
        language=language,
        keyterms=keyterms,
    )


def transcribe_audio(
    path: Path,
    content_type: str | None,
    enable_diarization: bool = False,
    language: str | None = None,
    keyterms: list[str] | None = None,
) -> dict[str, Any]:
    """Preprocess audio locally and transcribe via Deepgram Nova-3, Groq Whisper, or OpenAI ASR."""
    provider = resolved_asr_provider()
    _override_provider, override_model = get_stt_provider_override()
    if provider == "unconfigured":
        raise ProviderFailure(
            "ASR_PROCESSING_FAILED",
            "Configure an STT API key (Deepgram, Groq Whisper, or OpenAI) to enable audio transcription.",
        )
    with TemporaryDirectory(prefix="memo-audio-") as working_directory:
        prepared_path = Path(working_directory) / "prepared.wav"
        with decrypted_file_path(path) as plaintext_path:
            preprocess_audio(plaintext_path, prepared_path)
        if provider == "deepgram":
            return _transcribe_with_deepgram(
                prepared_path,
                enable_diarization,
                language=language,
                keyterms=keyterms,
                model_override=override_model,
            )
        if provider == "groq":
            return _transcribe_with_groq(
                prepared_path,
                enable_diarization,
                language=language,
                keyterms=keyterms,
                model_override=override_model,
            )
        return _transcribe_with_openai(
            prepared_path,
            enable_diarization,
            language=language,
            keyterms=keyterms,
            model_override=override_model,
        )
