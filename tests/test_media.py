import wave
from pathlib import Path

import numpy
import pytest

from youtube_translate.media import SAMPLE_RATE, is_url, load_audio


def write_wav(path: Path, samples: numpy.ndarray, sample_rate: int, channels: int) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(channels)
        wav_file.setsampwidth(2)
        wav_file.setframerate(sample_rate)
        wav_file.writeframes(samples.astype(numpy.int16).tobytes())


def test_audio_is_decoded_to_16_khz_mono(tmp_path: Path) -> None:
    path = tmp_path / "two_seconds_stereo_48k.wav"
    stereo_frames = numpy.full(2 * 48_000 * 2, 8192)
    write_wav(path, stereo_frames, sample_rate=48_000, channels=2)

    audio = load_audio(path)

    assert audio.dtype == numpy.float32
    assert len(audio) == 2 * SAMPLE_RATE
    assert numpy.allclose(audio[1000:-1000], 0.25, atol=0.01)


def test_a_file_that_is_not_media_fails_with_the_reason(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("not audio", encoding="utf-8")

    with pytest.raises(RuntimeError, match=r"could not decode .*notes\.txt"):
        load_audio(path)


def test_a_web_address_is_a_url_and_a_path_is_not() -> None:
    assert is_url("https://www.youtube.com/watch?v=a-video-id")
    assert not is_url("output/a-video-id/audio.webm")
