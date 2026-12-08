from collections.abc import Callable, Iterator, Sequence

import numpy
import pytest

from youtube_translate.media import SAMPLE_RATE, Audio
from youtube_translate.speech import (
    STREAMER_VOICE_SIMILARITY,
    SpeechRegion,
    SpokenLanguage,
    find_speech_regions,
    silence_all_but_the_streamer,
)
from youtube_translate.voice import Voice


class NoSpeechDetector:
    def detect_each(self, clips: Sequence[Audio]) -> Iterator[SpokenLanguage]:
        assert not clips, "there is no speech to detect a language in"
        return iter(())


class NoSpeechEmbedder:
    def embed_each(self, clips: Sequence[Audio]) -> Iterator[Voice]:
        assert not clips, "there is no speech to recognise a voice in"
        return iter(())


@pytest.mark.parametrize(
    ("language", "voice_similarity", "is_streamer_speech"),
    [
        (SpokenLanguage.GERMAN, 0.0, True),
        (SpokenLanguage.ENGLISH, STREAMER_VOICE_SIMILARITY, True),
        (SpokenLanguage.ENGLISH, STREAMER_VOICE_SIMILARITY - 0.01, False),
    ],
)
def test_streamer_speech_is_german_or_in_the_voice_that_speaks_german(
    language: SpokenLanguage, voice_similarity: float, is_streamer_speech: bool
) -> None:
    region = SpeechRegion(0.0, 1.0, language, voice_similarity)

    assert region.is_streamer_speech is is_streamer_speech


def test_only_the_streamer_stays_audible() -> None:
    audio = numpy.ones(6 * SAMPLE_RATE, dtype=numpy.float32)
    regions = [
        SpeechRegion(0.5, 1.0, SpokenLanguage.ENGLISH, voice_similarity=0.1),
        SpeechRegion(2.0, 3.0, SpokenLanguage.GERMAN, voice_similarity=0.7),
        SpeechRegion(4.0, 5.0, SpokenLanguage.ENGLISH, voice_similarity=0.6),
    ]

    kept = silence_all_but_the_streamer(audio, regions)

    assert numpy.all(kept[2 * SAMPLE_RATE : 3 * SAMPLE_RATE] == 1.0)
    assert numpy.all(kept[4 * SAMPLE_RATE : 5 * SAMPLE_RATE] == 1.0)
    assert numpy.count_nonzero(kept) == 2 * SAMPLE_RATE


def test_silencing_leaves_the_original_audio_untouched() -> None:
    audio = numpy.ones(SAMPLE_RATE, dtype=numpy.float32)

    silence_all_but_the_streamer(audio, [])

    assert numpy.all(audio == 1.0)


def test_silence_has_no_speech_regions() -> None:
    reported: list[tuple[float, float]] = []
    steps: list[str] = []
    silence = numpy.zeros(5 * SAMPLE_RATE, dtype=numpy.float32)

    def start_progress(step: str) -> Callable[[float, float], None]:
        steps.append(step)
        return lambda done, total: reported.append((done, total))

    regions = find_speech_regions(silence, NoSpeechDetector(), NoSpeechEmbedder(), start_progress)

    assert regions == []
    assert reported == []
    assert steps == ["detecting languages", "comparing voices"]
