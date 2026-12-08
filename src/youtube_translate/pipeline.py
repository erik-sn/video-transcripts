"""From a media file to a subtitle file, one saved stage at a time.

Each slow stage saves its result in the working directory. A later run reuses a saved
result instead of repeating the stage, so delete a stage's file to redo it.
"""

import json
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

from youtube_translate.media import load_audio
from youtube_translate.speech import (
    SpeechRegion,
    SpokenLanguage,
    SpokenLanguageDetector,
    find_speech_regions,
    silence_all_but_the_streamer,
)
from youtube_translate.storage import write_text_whole
from youtube_translate.subtitles import (
    SubtitleFormat,
    SubtitlePosition,
    build_cues,
    write_subtitles,
)
from youtube_translate.transcription import Transcriber
from youtube_translate.translation import Translator, translate_utterances
from youtube_translate.utterances import Word, group_words_into_utterances
from youtube_translate.voice import VoiceEmbedder

SPEECH_REGIONS_FILE = "speech_regions.json"
GERMAN_WORDS_FILE = "german_words.json"
TRANSLATIONS_FILE = "translations.json"
SECONDS_BETWEEN_PROGRESS_LINES = 30.0


@dataclass(frozen=True)
class Models:
    """How to load each model. A model is only loaded when its stage has to run."""

    load_language_detector: Callable[[], SpokenLanguageDetector]
    load_voice_embedder: Callable[[], VoiceEmbedder]
    load_transcriber: Callable[[], Transcriber]
    load_translator: Callable[[], Translator]


def generate_subtitles(
    audio_path: Path,
    working_directory: Path,
    subtitle_path: Path,
    subtitle_format: SubtitleFormat,
    subtitle_position: SubtitlePosition,
    models: Models,
) -> None:
    """Write English subtitles for the German speech in audio_path."""
    words = _german_words(audio_path, working_directory, models)
    utterances = group_words_into_utterances(words)
    _log(f"{len(utterances)} German utterances to translate")

    translated = translate_utterances(
        utterances,
        _LoadedOnFirstUse(models.load_translator),
        working_directory / TRANSLATIONS_FILE,
        ProgressLog("translating").report,
    )
    cues = build_cues(translated)
    write_subtitles(cues, subtitle_path, subtitle_format, subtitle_position)
    _log(f"wrote {len(cues)} subtitles to {subtitle_path}")


class _LoadedOnFirstUse:
    """A translator that is not loaded when every sentence already has a saved translation."""

    def __init__(self, load: Callable[[], Translator]) -> None:
        self._load = load
        self._translator: Translator | None = None

    def translate(self, german_text: str) -> str:
        if self._translator is None:
            self._translator = self._load()
        return self._translator.translate(german_text)


def _german_words(audio_path: Path, working_directory: Path, models: Models) -> list[Word]:
    words_path = working_directory / GERMAN_WORDS_FILE
    if words_path.exists():
        _log(f"reusing {words_path}")
        return [Word(**entry) for entry in json.loads(words_path.read_text(encoding="utf-8"))]

    _log(f"decoding {audio_path}")
    audio = load_audio(audio_path)

    regions_path = working_directory / SPEECH_REGIONS_FILE
    if regions_path.exists():
        _log(f"reusing {regions_path}")
        regions = _load_speech_regions(regions_path)
    else:
        regions = find_speech_regions(
            audio,
            models.load_language_detector(),
            models.load_voice_embedder(),
            start_progress=lambda step: ProgressLog(step).report,
        )
        _save_speech_regions(regions, regions_path)
    streamer_seconds = sum(
        region.end_seconds - region.start_seconds for region in regions if region.is_streamer_speech
    )
    _log(f"{_duration(streamer_seconds)} of streamer speech in {len(regions)} speech regions")

    streamer_audio = silence_all_but_the_streamer(audio, regions)
    words = models.load_transcriber().transcribe(streamer_audio, ProgressLog("transcribing").report)
    write_text_whole(
        words_path, json.dumps([asdict(word) for word in words], ensure_ascii=False, indent=1)
    )
    return words


def _save_speech_regions(regions: Sequence[SpeechRegion], path: Path) -> None:
    entries = [
        {
            "start_seconds": region.start_seconds,
            "end_seconds": region.end_seconds,
            "language": region.language.value,
            "voice_similarity": region.voice_similarity,
        }
        for region in regions
    ]
    write_text_whole(path, json.dumps(entries, indent=1))


def _load_speech_regions(path: Path) -> list[SpeechRegion]:
    return [
        SpeechRegion(
            start_seconds=entry["start_seconds"],
            end_seconds=entry["end_seconds"],
            language=SpokenLanguage(entry["language"]),
            voice_similarity=entry["voice_similarity"],
        )
        for entry in json.loads(path.read_text(encoding="utf-8"))
    ]


class ProgressLog:
    """Prints how far a stage is and how long it still needs, at most every 30 seconds."""

    def __init__(
        self,
        stage: str,
        clock: Callable[[], float] = time.monotonic,
        write: Callable[[str], None] | None = None,
    ) -> None:
        self._stage = stage
        self._clock = clock
        self._write = write or _log
        self._started = clock()
        self._last_written = self._started

    def report(self, done: float, total: float) -> None:
        now = self._clock()
        finished = done >= total
        if not finished and now - self._last_written < SECONDS_BETWEEN_PROGRESS_LINES:
            return
        self._last_written = now
        elapsed = now - self._started
        if finished or done <= 0:
            state = "done" if finished else "started"
            self._write(f"{self._stage}: {state} after {_duration(elapsed)}")
            return
        remaining = elapsed * (total - done) / done
        self._write(f"{self._stage}: {done / total:.0%}, about {_duration(remaining)} left")


def _duration(seconds: float) -> str:
    whole_seconds = round(seconds)
    hours, remainder = divmod(whole_seconds, 3600)
    minutes, remaining_seconds = divmod(remainder, 60)
    if hours:
        return f"{hours}h{minutes:02}m"
    if minutes:
        return f"{minutes}m{remaining_seconds:02}s"
    return f"{remaining_seconds}s"


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)
