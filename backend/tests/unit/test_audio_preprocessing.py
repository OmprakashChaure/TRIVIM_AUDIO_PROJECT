import math
import wave

from app.modules.transcription import audio_preprocessing


def test_preprocessing_resamples_filters_and_masks_silence(tmp_path, monkeypatch):
    source = tmp_path / "source.wav"
    destination = tmp_path / "prepared.wav"
    sample_rate = 44_100
    duration_seconds = 0.6
    frames = int(sample_rate * duration_seconds)
    with wave.open(str(source), "wb") as audio:
        audio.setnchannels(2)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        samples = bytearray()
        for index in range(frames):
            value = int(12_000 * math.sin(2 * math.pi * 440 * index / sample_rate))
            samples.extend(value.to_bytes(2, "little", signed=True) * 2)
        audio.writeframes(samples)

    class SpeechAtFrame:
        def __init__(self, _aggressiveness):
            self.frame_index = 0

        def is_speech(self, _frame, rate):
            assert rate == 16_000
            self.frame_index += 1
            return self.frame_index == 10

    monkeypatch.setattr(audio_preprocessing.webrtcvad, "Vad", SpeechAtFrame)
    assert audio_preprocessing.preprocess_audio(source, destination) == 1

    with wave.open(str(destination), "rb") as processed:
        assert processed.getnchannels() == 1
        assert processed.getsampwidth() == 2
        assert processed.getframerate() == 16_000
        assert processed.getnframes() == 9_600
        first_frame = processed.readframes(480)
        processed.setpos(9 * 480)
        speech_frame = processed.readframes(480)
        assert first_frame == bytes(len(first_frame))
        assert any(speech_frame)


def test_preprocessing_attenuates_low_frequency_noise(tmp_path, monkeypatch):
    source = tmp_path / "noise.wav"
    destination = tmp_path / "denoised.wav"
    sample_rate = 44_100
    frames = int(sample_rate * 0.6)
    with wave.open(str(source), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(sample_rate)
        samples = (
            int(10_000 * math.sin(2 * math.pi * 35 * index / sample_rate)).to_bytes(
                2,
                "little",
                signed=True,
            )
            for index in range(frames)
        )
        audio.writeframes(b"".join(samples))

    class SpeechEverywhere:
        def __init__(self, _aggressiveness):
            pass

        def is_speech(self, _frame, _rate):
            return True

    monkeypatch.setattr(audio_preprocessing.webrtcvad, "Vad", SpeechEverywhere)
    audio_preprocessing.preprocess_audio(source, destination)

    with wave.open(str(destination), "rb") as processed:
        samples = processed.readframes(processed.getnframes())
    values = [
        int.from_bytes(samples[index : index + 2], "little", signed=True)
        for index in range(0, len(samples), 2)
    ]
    output_rms = math.sqrt(sum(value * value for value in values) / len(values))
    input_rms = 10_000 / math.sqrt(2)
    assert output_rms < input_rms * 0.25
