import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from omnivoice.cli.demo import (
    _has_suspicious_leading_audio_island,
    _reference_audio_error,
    _to_pcm16,
)
from omnivoice.models.omnivoice import OmniVoice


class DemoAsrFlowTests(unittest.TestCase):
    def test_pcm16_conversion_clips_instead_of_wrapping(self) -> None:
        waveform = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)

        pcm = _to_pcm16(waveform)

        np.testing.assert_array_equal(
            pcm,
            np.array([-32767, -32767, 0, 32767, 32767], dtype=np.int16),
        )

    def test_leading_audio_island_is_advisory_detected(self) -> None:
        sample_rate = 24_000
        waveform = np.concatenate(
            [
                np.zeros(int(0.1 * sample_rate), dtype=np.float32),
                np.full(int(0.3 * sample_rate), 0.3, dtype=np.float32),
                np.zeros(int(0.35 * sample_rate), dtype=np.float32),
                np.full(int(0.8 * sample_rate), 0.2, dtype=np.float32),
            ]
        )

        self.assertTrue(_has_suspicious_leading_audio_island(waveform, sample_rate))

    def test_continuous_speech_is_not_a_leading_audio_island(self) -> None:
        sample_rate = 24_000
        waveform = np.full(int(1.5 * sample_rate), 0.2, dtype=np.float32)

        self.assertFalse(_has_suspicious_leading_audio_island(waveform, sample_rate))

    def test_reference_duration_is_validated_before_asr(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            short = _write_silent_wav(Path(directory) / "short.wav", 2.0)
            valid = _write_silent_wav(Path(directory) / "valid.wav", 4.0)
            long = _write_silent_wav(Path(directory) / "long.wav", 11.0)

            self.assertIn("2.0 giây", _reference_audio_error(str(short), 24_000))
            self.assertIsNone(_reference_audio_error(str(valid), 24_000))
            self.assertIn("11.0 giây", _reference_audio_error(str(long), 24_000))

    def test_transcribe_forwards_the_reference_language_hint(self) -> None:
        calls = []
        model = OmniVoice.__new__(OmniVoice)
        model._asr_pipe = lambda audio, **kwargs: (
            calls.append(kwargs) or {"text": " xin chào "}
        )

        transcript = model.transcribe(
            (np.zeros(16_000, dtype=np.float32), 16_000), language="vi"
        )

        self.assertEqual(transcript, "xin chào")
        self.assertEqual(
            calls,
            [{"generate_kwargs": {"task": "transcribe", "language": "vi"}}],
        )


def _write_silent_wav(path: Path, duration_seconds: float) -> Path:
    sample_rate = 24_000
    frames = b"\x00\x00" * int(sample_rate * duration_seconds)
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(frames)
    return path


if __name__ == "__main__":
    unittest.main()
