from youtube_translate.media import SAMPLE_RATE
from youtube_translate.transcription import (
    ThreadTime,
    group_speech_into_pieces,
    place_in_recording,
)
from youtube_translate.utterances import Word

# Two stretches of speech, two seconds each, with 26 seconds of silence between them.
# Joined, the first runs from 0 to 2 seconds and the second from 2 to 4.
TWO_STRETCHES = [(10 * SAMPLE_RATE, 12 * SAMPLE_RATE), (38 * SAMPLE_RATE, 40 * SAMPLE_RATE)]


def test_speech_is_grouped_until_a_piece_has_enough() -> None:
    speech = [(0, 40), (100, 140), (200, 240), (300, 340)]

    pieces = group_speech_into_pieces(speech, piece_speech_samples=80)

    assert pieces == [[(0, 40), (100, 140)], [(200, 240), (300, 340)]]


def test_a_piece_never_cuts_a_stretch_of_speech() -> None:
    speech = [(0, 500), (600, 610)]

    pieces = group_speech_into_pieces(speech, piece_speech_samples=80)

    assert pieces == [[(0, 500)], [(600, 610)]]


def test_speech_left_over_at_the_end_is_its_own_piece() -> None:
    speech = [(0, 80), (100, 110)]

    pieces = group_speech_into_pieces(speech, piece_speech_samples=80)

    assert pieces == [[(0, 80)], [(100, 110)]]


def test_no_speech_gives_no_pieces() -> None:
    assert group_speech_into_pieces([], piece_speech_samples=80) == []


def test_words_get_the_time_of_their_stretch_in_the_recording() -> None:
    heard = [Word(0.5, 1.0, "Was"), Word(2.5, 3.0, "Den")]

    placed = place_in_recording(heard, TWO_STRETCHES)

    assert placed == [Word(10.5, 11.0, "Was"), Word(38.5, 39.0, "Den")]


def test_a_word_that_starts_before_a_join_belongs_to_the_speech_after_it() -> None:
    """Whisper heard "Den" start a quarter second before the join. It is spoken after it."""
    heard = [Word(1.0, 1.5, "machen?"), Word(1.75, 2.25, "Den"), Word(2.25, 2.5, "Schnee")]

    placed = place_in_recording(heard, TWO_STRETCHES)

    assert placed == [
        Word(11.0, 11.5, "machen?"),
        Word(38.0, 38.25, "Den"),
        Word(38.25, 38.5, "Schnee"),
    ]


def test_a_word_that_ends_exactly_at_a_join_stays_before_it() -> None:
    placed = place_in_recording([Word(1.5, 2.0, "was?")], TWO_STRETCHES)

    assert placed == [Word(11.5, 12.0, "was?")]


def test_a_word_heard_past_the_end_of_the_speech_ends_with_the_speech() -> None:
    placed = place_in_recording([Word(3.75, 4.5, "okay?")], TWO_STRETCHES)

    assert placed == [Word(39.75, 40.0, "okay?")]


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_pieces_that_started_together_count_as_nearly_done_when_the_first_finishes() -> None:
    """Four pieces of a minute of speech each, on two threads, ten minutes a piece."""
    clock = FakeClock()
    thread_time = ThreadTime([60.0, 60.0, 60.0, 60.0], clock)
    thread_time.start(0)
    thread_time.start(1)
    clock.now = 600.0

    thread_time.finish(0)

    # Twenty thread minutes of forty: half done, not a quarter.
    assert thread_time.spent_and_expected() == (1200.0, 2400.0)


def test_a_longer_piece_is_expected_to_take_longer() -> None:
    clock = FakeClock()
    thread_time = ThreadTime([60.0, 120.0], clock)
    thread_time.start(0)
    clock.now = 600.0

    thread_time.finish(0)

    assert thread_time.spent_and_expected() == (600.0, 1800.0)


def test_a_piece_that_runs_long_does_not_count_for_more_than_itself() -> None:
    clock = FakeClock()
    thread_time = ThreadTime([60.0, 60.0, 60.0], clock)
    thread_time.start(0)
    thread_time.start(1)
    clock.now = 600.0
    thread_time.finish(0)

    clock.now = 5000.0

    assert thread_time.spent_and_expected() == (1200.0, 1800.0)


def test_there_is_no_pace_before_the_first_piece_finishes() -> None:
    clock = FakeClock()
    thread_time = ThreadTime([60.0, 60.0], clock)
    thread_time.start(0)
    clock.now = 300.0

    assert thread_time.spent_and_expected() == (0.0, 0.0)


def test_when_every_piece_has_finished_all_the_expected_time_is_spent() -> None:
    clock = FakeClock()
    thread_time = ThreadTime([61.0, 67.0, 59.0], clock)
    for piece, finished_at in enumerate([611.3, 1207.9, 1777.7]):
        thread_time.start(piece)
        clock.now = finished_at
        thread_time.finish(piece)

    spent, expected = thread_time.spent_and_expected()

    assert spent == expected
