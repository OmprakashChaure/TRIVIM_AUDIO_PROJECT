import logging
import shutil
import subprocess
import wave
from pathlib import Path

import imageio_ffmpeg
import webrtcvad

from ..llm_providers.base import ProviderFailure

logger = logging.getLogger(__name__)
SAMPLE_RATE = 16_000
FRAME_DURATION_MS = 30
FRAME_SAMPLES = SAMPLE_RATE * FRAME_DURATION_MS // 1000
FRAME_BYTES = FRAME_SAMPLES * 2
VAD_PADDING_FRAMES = 7


def preprocess_audio(source: Path, destination: Path) -> int:
    filtered_path = destination.with_name(f"{destination.stem}-filtered.wav")
    destination.parent.mkdir(parents=True, exist_ok=True)
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(source),
        "-map",
        "0:a:0",
        "-vn",
        "-af",
        "highpass=f=80,afftdn=nr=6:nf=-35,aresample=16000",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-c:a",
        "pcm_s16le",
        str(filtered_path),
    ]
    try:
        result = subprocess.run(
            command,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=900,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as error:
        logger.warning("Local audio preprocessing could not run: %s", type(error).__name__)
        raise ProviderFailure(
            "AUDIO_PREPROCESSING_FAILED",
            "The server could not prepare the audio for transcription.",
        ) from error
    if result.returncode != 0:
        logger.warning("Local audio preprocessing failed with exit code %s.", result.returncode)
        raise ProviderFailure(
            "AUDIO_PREPROCESSING_FAILED",
            "The uploaded audio could not be decoded or processed.",
        )
    try:
        return _apply_voice_activity_mask(filtered_path, destination)
    except (OSError, ValueError, wave.Error) as error:
        logger.warning("Voice activity detection failed: %s", type(error).__name__)
        raise ProviderFailure(
            "AUDIO_PREPROCESSING_FAILED",
            "The server could not detect speech in the prepared audio.",
        ) from error
    finally:
        filtered_path.unlink(missing_ok=True)


def _apply_voice_activity_mask(source: Path, destination: Path) -> int:
    detector = webrtcvad.Vad(1)
    speech_flags: list[bool] = []
    with wave.open(str(source), "rb") as audio:
        if (
            audio.getnchannels() != 1
            or audio.getsampwidth() != 2
            or audio.getframerate() != SAMPLE_RATE
        ):
            raise ValueError("VAD requires mono 16-bit audio at 16 kHz.")
        while frame := audio.readframes(FRAME_SAMPLES):
            speech_flags.append(
                len(frame) != FRAME_BYTES or detector.is_speech(frame, SAMPLE_RATE)
            )
    if not speech_flags:
        raise ValueError("The processed audio contains no samples.")
    speech_count = sum(speech_flags)
    if not speech_count:
        logger.info("Voice activity detection found no speech; retaining filtered audio.")
        shutil.copyfile(source, destination)
        return 0

    prefix_counts = [0]
    for is_speech in speech_flags:
        prefix_counts.append(prefix_counts[-1] + int(is_speech))
    keep_flags = [
        prefix_counts[min(len(speech_flags), index + VAD_PADDING_FRAMES + 1)]
        - prefix_counts[max(0, index - VAD_PADDING_FRAMES)]
        > 0
        for index in range(len(speech_flags))
    ]
    with wave.open(str(source), "rb") as audio, wave.open(str(destination), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(SAMPLE_RATE)
        for keep_frame in keep_flags:
            frame = audio.readframes(FRAME_SAMPLES)
            output.writeframesraw(frame if keep_frame else bytes(len(frame)))
    return speech_count
