"""Finding the streamer's speech, so that only it is transcribed.

The stream has one audio track: the streamer's German on top of English game dialogue.
Whisper told to write German translates that English dialogue into German text, and after
that nothing in the text says it was the game. So each stretch of speech is judged by its
sound, before anything is transcribed: by its language, and by whose voice it is.
"""

import enum
from collections.abc import Callable, Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Protocol

import numpy
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps

from youtube_translate.media import SAMPLE_RATE, Audio
from youtube_translate.voice import Voice, VoiceEmbedder, similarity_to_shared_voice

# The smallest Whisper model that agreed with the larger ones on the sample stream.
LANGUAGE_MODEL = "base"
# Short regions keep a streamer's remark apart from the game line that follows it.
MINIMUM_SILENCE_MILLISECONDS = 300
MAXIMUM_REGION_SECONDS = 6.0
REGION_PADDING_MILLISECONDS = 200
# Set on 20 minutes of the sample stream. The streamer's English scored 0.4 to 0.8 against
# their German there, and the game's voices 0.35 at most, except for one line at 0.40.
STREAMER_VOICE_SIMILARITY = 0.4


class SpokenLanguage(enum.Enum):
    GERMAN = "de"
    ENGLISH = "en"


@dataclass(frozen=True)
class SpeechRegion:
    """A stretch of audio in which someone speaks."""

    start_seconds: float
    end_seconds: float
    language: SpokenLanguage
    # How much the voice resembles the voice of the stream's German speech, from -1 to 1.
    voice_similarity: float

    @property
    def is_streamer_speech(self) -> bool:
        """German, or English words in the voice that speaks the German."""
        return (
            self.language is SpokenLanguage.GERMAN
            or self.voice_similarity >= STREAMER_VOICE_SIMILARITY
        )


class SpokenLanguageDetector(Protocol):
    def detect_each(self, clips: Sequence[Audio]) -> Iterator[SpokenLanguage]:
        """The language spoken in each clip, in the order of the clips."""
        ...


class WhisperSpokenLanguageDetector:
    """Decides between German and English with Whisper's language detection.

    Clips are detected in parallel, one thread each. Whisper's encoder hardly gets faster
    with more threads, so many clips at once is what uses the whole CPU.
    """

    def __init__(self, cpu_threads: int) -> None:
        self._cpu_threads = cpu_threads
        self._model = WhisperModel(
            LANGUAGE_MODEL,
            device="cpu",
            compute_type="int8",
            cpu_threads=1,
            num_workers=cpu_threads,
        )

    def detect_each(self, clips: Sequence[Audio]) -> Iterator[SpokenLanguage]:
        with ThreadPoolExecutor(max_workers=self._cpu_threads) as pool:
            yield from pool.map(self._detect, clips)

    def _detect(self, clip: Audio) -> SpokenLanguage:
        _, _, probabilities = self._model.detect_language(clip)
        probability_of = dict(probabilities)
        # Only these two are spoken on the stream, so the other languages Whisper knows are
        # ignored. Short German clips otherwise come out as Dutch now and then.
        is_german = probability_of.get("de", 0.0) > probability_of.get("en", 0.0)
        return SpokenLanguage.GERMAN if is_german else SpokenLanguage.ENGLISH


def find_speech_regions(
    audio: Audio,
    detector: SpokenLanguageDetector,
    embedder: VoiceEmbedder,
    start_progress: Callable[[str], Callable[[float, float], None]],
) -> list[SpeechRegion]:
    """Find every stretch of speech, its language, and how much it sounds like the streamer.

    The streamer's voice is not known beforehand. It is taken to be the voice that speaks
    the German, because the game speaks English.

    start_progress is called with the name of each step as it starts. What it returns is
    called with the seconds of audio handled so far and the total.
    """
    voiced = get_speech_timestamps(
        audio,
        VadOptions(
            min_silence_duration_ms=MINIMUM_SILENCE_MILLISECONDS,
            max_speech_duration_s=MAXIMUM_REGION_SECONDS,
            speech_pad_ms=REGION_PADDING_MILLISECONDS,
        ),
    )
    spans = [(int(span["start"]) / SAMPLE_RATE, int(span["end"]) / SAMPLE_RATE) for span in voiced]
    clips = [audio[int(span["start"]) : int(span["end"])] for span in voiced]
    total_seconds = len(audio) / SAMPLE_RATE

    on_progress = start_progress("detecting languages")
    languages: list[SpokenLanguage] = []
    for (_, end_seconds), language in zip(spans, detector.detect_each(clips), strict=True):
        languages.append(language)
        on_progress(end_seconds, total_seconds)

    on_progress = start_progress("comparing voices")
    voices: list[Voice] = []
    for (_, end_seconds), voice in zip(spans, embedder.embed_each(clips), strict=True):
        voices.append(voice)
        on_progress(end_seconds, total_seconds)

    similarities = similarity_to_shared_voice(
        voices,
        is_reference=[language is SpokenLanguage.GERMAN for language in languages],
        weights=[end_seconds - start_seconds for start_seconds, end_seconds in spans],
    )
    return [
        SpeechRegion(start_seconds, end_seconds, language, similarity)
        for (start_seconds, end_seconds), language, similarity in zip(
            spans, languages, similarities, strict=True
        )
    ]


def silence_all_but_the_streamer(audio: Audio, regions: Sequence[SpeechRegion]) -> Audio:
    """A copy of the audio in which only the streamer's speech can be heard."""
    kept = numpy.zeros_like(audio)
    for region in regions:
        if region.is_streamer_speech:
            start_sample = round(region.start_seconds * SAMPLE_RATE)
            end_sample = round(region.end_seconds * SAMPLE_RATE)
            kept[start_sample:end_sample] = audio[start_sample:end_sample]
    return kept
