import itertools

from youtube_translate.subtitles import (
    GAP_BETWEEN_CUES_SECONDS,
    MAXIMUM_LINE_CHARACTERS,
    MINIMUM_CUE_SECONDS,
    Cue,
    SubtitleFormat,
    SubtitlePosition,
    build_cues,
    render_subtitles,
)
from youtube_translate.utterances import Utterance


def test_short_utterance_becomes_one_single_line_cue() -> None:
    cues = build_cues([Utterance(10.0, 13.0, "Next we're going grocery shopping")])

    assert cues == [Cue(10.0, 13.0, ("Next we're going grocery shopping",))]


def test_utterance_longer_than_one_line_is_split_into_two_balanced_lines() -> None:
    text = "And with that we have just sold our soul to them"

    (cue,) = build_cues([Utterance(0.0, 5.0, text)])

    assert cue.lines == ("And with that we have", "just sold our soul to them")


def test_no_line_exceeds_the_maximum_length() -> None:
    text = " ".join(["I am driving really properly by the standards of this game"] * 6)

    cues = build_cues([Utterance(0.0, 30.0, text)])

    assert all(len(line) <= MAXIMUM_LINE_CHARACTERS for cue in cues for line in cue.lines)
    assert all(len(cue.lines) <= 2 for cue in cues)
    assert " ".join(line for cue in cues for line in cue.lines) == text


def test_a_long_utterance_is_split_into_cues_of_similar_length() -> None:
    """Filling the first cue to the brim would leave "that." as a cue of its own."""
    text = (
        "It feels like that's how the parents come in with a movie like that, in a scene like that."
    )

    cues = build_cues([Utterance(0.0, 6.0, text)])

    assert [" ".join(cue.lines) for cue in cues] == [
        "It feels like that's how the parents come in",
        "with a movie like that, in a scene like that.",
    ]


def test_a_long_utterance_is_split_after_punctuation_when_that_is_nearly_even() -> None:
    text = (
        "I thought I could rewrite the past briefly, but apparently the game does not allow that."
    )

    cues = build_cues([Utterance(0.0, 6.0, text)])

    assert [" ".join(cue.lines) for cue in cues] == [
        "I thought I could rewrite the past briefly,",
        "but apparently the game does not allow that.",
    ]


def test_cues_of_a_long_utterance_share_its_time_in_order() -> None:
    text = " ".join(["I am driving really properly by the standards of this game"] * 6)

    cues = build_cues([Utterance(100.0, 130.0, text)])

    assert len(cues) > 1
    assert cues[0].start_seconds == 100.0
    assert all(
        earlier.end_seconds <= later.start_seconds for earlier, later in itertools.pairwise(cues)
    )
    assert cues[-1].end_seconds >= 130.0


def test_a_quickly_spoken_cue_stays_up_long_enough_to_read() -> None:
    (cue,) = build_cues([Utterance(5.0, 5.3, "Oops.")])

    assert cue.end_seconds == 5.0 + MINIMUM_CUE_SECONDS


def test_a_cue_never_runs_into_the_next_one() -> None:
    first, second = build_cues(
        [Utterance(5.0, 5.3, "Oops."), Utterance(5.5, 8.0, "The car is a bit wrecked")]
    )

    assert first.end_seconds == 5.5 - GAP_BETWEEN_CUES_SECONDS
    assert first.end_seconds < second.start_seconds


def test_an_utterance_without_text_produces_no_cue() -> None:
    assert build_cues([Utterance(1.0, 2.0, "   ")]) == []


def test_srt_numbers_cues_and_formats_times_with_milliseconds() -> None:
    cues = [
        Cue(3723.5, 3725.25, ("First line", "second line")),
        Cue(3726.0, 3727.0, ("Next",)),
    ]

    rendered = render_subtitles(cues, SubtitleFormat.SRT, SubtitlePosition.BOTTOM)

    assert rendered == (
        "1\n01:02:03,500 --> 01:02:05,250\nFirst line\nsecond line\n"
        "\n"
        "2\n01:02:06,000 --> 01:02:07,000\nNext\n"
    )


def test_srt_at_the_top_tags_every_cue() -> None:
    rendered = render_subtitles(
        [Cue(0.0, 1.0, ("Hello",))], SubtitleFormat.SRT, SubtitlePosition.TOP
    )

    assert "{\\an8}Hello" in rendered


def test_ass_writes_one_dialogue_line_per_cue_with_centisecond_times() -> None:
    cues = [Cue(3723.5, 3725.25, ("First line", "second line"))]

    rendered = render_subtitles(cues, SubtitleFormat.ASS, SubtitlePosition.TOP)

    dialogue_lines = [line for line in rendered.splitlines() if line.startswith("Dialogue:")]
    assert dialogue_lines == [
        "Dialogue: 0,1:02:03.50,1:02:05.25,Default,,0,0,0,,First line\\Nsecond line"
    ]


def test_ass_position_sets_the_style_alignment() -> None:
    def style_alignment(position: SubtitlePosition) -> str:
        rendered = render_subtitles([], SubtitleFormat.ASS, position)
        (style_line,) = [line for line in rendered.splitlines() if line.startswith("Style:")]
        return style_line.split(",")[18]

    assert style_alignment(SubtitlePosition.TOP) == "8"
    assert style_alignment(SubtitlePosition.BOTTOM) == "2"


def test_ass_text_cannot_open_a_formatting_block() -> None:
    rendered = render_subtitles(
        [Cue(0.0, 1.0, ("a {\\b1}bold{\\b0} claim",))], SubtitleFormat.ASS, SubtitlePosition.TOP
    )

    assert "{" not in rendered.split("[Events]")[1]
