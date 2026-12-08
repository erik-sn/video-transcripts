import numpy
import pytest

from youtube_translate.media import SAMPLE_RATE
from youtube_translate.voice import (
    MEL_BINS,
    Voice,
    filter_bank_features,
    similarity_to_shared_voice,
)


def voice(*direction: float) -> Voice:
    vector = numpy.array(direction, dtype=numpy.float32)
    return vector / numpy.linalg.norm(vector)


def test_a_voice_like_the_references_scores_high_and_a_different_one_low() -> None:
    voices = [voice(1.0, 0.0), voice(0.9, 0.1), voice(0.0, 1.0)]

    similarities = similarity_to_shared_voice(
        voices, is_reference=[True, False, False], weights=[1.0, 1.0, 1.0]
    )

    assert similarities[0] == pytest.approx(1.0)
    assert similarities[1] > 0.9
    assert similarities[2] == pytest.approx(0.0, abs=1e-6)


def test_a_long_reference_clip_counts_for_more_than_a_short_one() -> None:
    long_clip, short_clip = voice(1.0, 0.0), voice(0.0, 1.0)

    to_long, to_short = similarity_to_shared_voice(
        [long_clip, short_clip], is_reference=[True, True], weights=[5.0, 1.0]
    )

    assert to_long > to_short


def test_without_a_reference_nothing_is_similar() -> None:
    similarities = similarity_to_shared_voice(
        [voice(1.0, 0.0), voice(0.0, 1.0)], is_reference=[False, False], weights=[1.0, 1.0]
    )

    assert similarities == [0.0, 0.0]


def test_a_clip_too_short_to_have_a_voice_is_similar_to_nothing() -> None:
    no_voice = numpy.zeros(0, dtype=numpy.float32)

    similarities = similarity_to_shared_voice(
        [voice(1.0, 0.0), no_voice], is_reference=[True, True], weights=[1.0, 1.0]
    )

    assert similarities == [pytest.approx(1.0), 0.0]


def test_features_are_one_row_per_hundredth_of_a_second_with_the_mean_removed() -> None:
    noise = numpy.random.default_rng(seed=7).uniform(-0.5, 0.5, SAMPLE_RATE)

    features = filter_bank_features(noise.astype(numpy.float32))

    # The first row needs a whole 25 millisecond window, so one second has 98 rows, not 100.
    assert features.shape == (98, MEL_BINS)
    assert features.dtype == numpy.float32
    assert numpy.allclose(features.mean(axis=0), 0.0, atol=1e-3)


def test_a_clip_shorter_than_one_window_has_no_features() -> None:
    click = numpy.ones(SAMPLE_RATE // 100, dtype=numpy.float32)

    features = filter_bank_features(click)

    assert features.shape == (0, MEL_BINS)
