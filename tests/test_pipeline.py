import json
import wave
from collections.abc import Callable
from pathlib import Path
from typing import NoReturn

import numpy

from youtube_translate.media import SAMPLE_RATE, Audio
from youtube_translate.pipeline import (
    GERMAN_WORDS_FILE,
    SPEECH_REGIONS_FILE,
    Models,
    ProgressLog,
    generate_subtitles,
)
from youtube_translate.speech import SpokenLanguage
from youtube_translate.subtitles import SubtitleFormat, SubtitlePosition
from youtube_translate.transcription import Transcriber
from youtube_translate.translation import Translator
from youtube_translate.utterances import Word


class OneSentenceTranscriber:
    """Stands in for Whisper: always hears the same sentence and keeps the audio it was given."""

    def __init__(self) -> None:
        self.heard: Audio | None = None

    def transcribe(self, audio: Audio, on_progress: Callable[[float, float], None]) -> list[Word]:
        self.heard = audio
        return [Word(2.0, 2.4, "Alles"), Word(2.4, 2.9, "klar.")]


class UpperCaseTranslator:
    def translate(self, german_text: str) -> str:
        return german_text.upper()


def must_not_load(model: str) -> Callable[[], NoReturn]:
    def load() -> NoReturn:
        raise AssertionError(f"the {model} was loaded although its stage was already saved")

    return load


def models(
    load_transcriber: Callable[[], Transcriber] = OneSentenceTranscriber,
    load_translator: Callable[[], Translator] = UpperCaseTranslator,
) -> Models:
    """The speech regions are saved beforehand, so the models that find speech are not needed."""
    return Models(
        load_language_detector=must_not_load("language detector"),
        load_voice_embedder=must_not_load("voice embedder"),
        load_transcriber=load_transcriber,
        load_translator=load_translator,
    )


def write_constant_tone(path: Path, seconds: int) -> None:
    with wave.open(str(path), "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(SAMPLE_RATE)
        wav_file.writeframes(numpy.full(seconds * SAMPLE_RATE, 8192, dtype=numpy.int16).tobytes())


def write_speech_regions(working_directory: Path) -> None:
    """One second of the game talking, then one second of the streamer."""
    regions = [
        {
            "start_seconds": 0.5,
            "end_seconds": 1.5,
            "language": SpokenLanguage.ENGLISH.value,
            "voice_similarity": 0.1,
        },
        {
            "start_seconds": 2.0,
            "end_seconds": 3.0,
            "language": SpokenLanguage.GERMAN.value,
            "voice_similarity": 0.7,
        },
    ]
    (working_directory / SPEECH_REGIONS_FILE).write_text(json.dumps(regions), encoding="utf-8")


def run(working_directory: Path, pipeline_models: Models) -> str:
    subtitle_path = working_directory / "stream.srt"
    generate_subtitles(
        audio_path=working_directory / "audio.wav",
        working_directory=working_directory,
        subtitle_path=subtitle_path,
        subtitle_format=SubtitleFormat.SRT,
        subtitle_position=SubtitlePosition.BOTTOM,
        models=pipeline_models,
    )
    return subtitle_path.read_text(encoding="utf-8")


def test_the_subtitle_file_holds_the_translation_at_the_time_it_was_spoken(tmp_path: Path) -> None:
    write_constant_tone(tmp_path / "audio.wav", seconds=4)
    write_speech_regions(tmp_path)

    subtitles = run(tmp_path, models())

    assert subtitles == "1\n00:00:02,000 --> 00:00:03,200\nALLES KLAR.\n"


def test_the_transcriber_only_hears_the_streamer(tmp_path: Path) -> None:
    write_constant_tone(tmp_path / "audio.wav", seconds=4)
    write_speech_regions(tmp_path)
    transcriber = OneSentenceTranscriber()

    run(tmp_path, models(load_transcriber=lambda: transcriber))

    assert transcriber.heard is not None
    game_region = transcriber.heard[round(0.5 * SAMPLE_RATE) : round(1.5 * SAMPLE_RATE)]
    streamer_region = transcriber.heard[2 * SAMPLE_RATE : 3 * SAMPLE_RATE]
    assert not numpy.any(game_region)
    assert numpy.all(streamer_region != 0.0)


def test_a_second_run_reuses_the_saved_transcription_and_translations(tmp_path: Path) -> None:
    write_constant_tone(tmp_path / "audio.wav", seconds=4)
    write_speech_regions(tmp_path)
    first_subtitles = run(tmp_path, models())
    (tmp_path / "audio.wav").unlink()

    second_subtitles = run(
        tmp_path,
        models(
            load_transcriber=must_not_load("transcriber"),
            load_translator=must_not_load("translator"),
        ),
    )

    assert (tmp_path / GERMAN_WORDS_FILE).exists()
    assert second_subtitles == first_subtitles


def test_progress_is_written_at_most_every_thirty_seconds() -> None:
    now = 0.0
    lines: list[str] = []
    progress = ProgressLog("transcribing", clock=lambda: now, write=lines.append)

    now = 10.0
    progress.report(100.0, 1000.0)
    now = 40.0
    progress.report(400.0, 1000.0)
    now = 50.0
    progress.report(500.0, 1000.0)

    assert lines == ["transcribing: 40%, about 1m00s left"]


def test_progress_always_reports_the_end() -> None:
    now = 0.0
    lines: list[str] = []
    progress = ProgressLog("translating", clock=lambda: now, write=lines.append)

    now = 5.0
    progress.report(3.0, 3.0)

    assert lines == ["translating: done after 5s"]
