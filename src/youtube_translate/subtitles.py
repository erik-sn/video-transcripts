"""Subtitle cues: sized for reading, written as ASS or SRT."""

import enum
import itertools
import math
import textwrap
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from youtube_translate.storage import write_text_whole
from youtube_translate.utterances import Utterance

MAXIMUM_LINE_CHARACTERS = 42
MAXIMUM_LINES_PER_CUE = 2
MINIMUM_CUE_SECONDS = 1.2
READING_CHARACTERS_PER_SECOND = 17.0
GAP_BETWEEN_CUES_SECONDS = 0.1
# Where a long utterance is broken into cues: after punctuation rather than mid-phrase,
# as long as that leaves the cues no more than this many characters off equal length.
PUNCTUATION_BREAK_BONUS_CHARACTERS = 12
BREAK_PUNCTUATION = (".", ",", "!", "?", ";", ":", "…")

# The ASS canvas. Players scale it to the real video size.
CANVAS_WIDTH = 1920
CANVAS_HEIGHT = 1080
FONT_SIZE = 44
SIDE_MARGIN = 60
# Clears the game's compass at the top and its own subtitles at the bottom.
VERTICAL_MARGIN = 110


class SubtitleFormat(enum.Enum):
    ASS = "ass"
    SRT = "srt"


class SubtitlePosition(enum.Enum):
    TOP = "top"
    BOTTOM = "bottom"


@dataclass(frozen=True)
class Cue:
    """One subtitle on screen."""

    start_seconds: float
    end_seconds: float
    lines: tuple[str, ...]

    @property
    def character_count(self) -> int:
        return sum(len(line) for line in self.lines)


def build_cues(utterances: Sequence[Utterance]) -> list[Cue]:
    """Turn utterances into cues of at most two short lines that stay up long enough to read."""
    cues: list[Cue] = []
    for utterance in utterances:
        cues.extend(_split_into_cues(utterance))
    return _give_reading_time(cues)


def render_subtitles(
    cues: Sequence[Cue], subtitle_format: SubtitleFormat, position: SubtitlePosition
) -> str:
    match subtitle_format:
        case SubtitleFormat.ASS:
            return _render_ass(cues, position)
        case SubtitleFormat.SRT:
            return _render_srt(cues, position)


def write_subtitles(
    cues: Sequence[Cue],
    path: Path,
    subtitle_format: SubtitleFormat,
    position: SubtitlePosition,
) -> None:
    write_text_whole(path, render_subtitles(cues, subtitle_format, position))


def _split_into_cues(utterance: Utterance) -> list[Cue]:
    """A long utterance becomes several cues that share its time in proportion to their length."""
    cue_texts = _split_into_cue_texts(utterance.text)
    total_characters = sum(len(text) for text in cue_texts)
    duration = utterance.end_seconds - utterance.start_seconds
    cues: list[Cue] = []
    start_seconds = utterance.start_seconds
    for text in cue_texts:
        end_seconds = start_seconds + duration * len(text) / total_characters
        cues.append(Cue(start_seconds, end_seconds, _balance_lines(text)))
        start_seconds = end_seconds
    return cues


def _split_into_cue_texts(text: str) -> list[str]:
    """Split text into as few cues as it fits in, of similar length.

    Filling one cue after the other would leave the last one with a lone word.
    """
    wrapped_lines = textwrap.wrap(text, width=MAXIMUM_LINE_CHARACTERS)
    words = text.split()
    cue_count = math.ceil(len(wrapped_lines) / MAXIMUM_LINES_PER_CUE)
    while cue_count < len(words):
        cue_texts = _split_evenly(words, cue_count)
        if all(_fits_in_one_cue(cue_text) for cue_text in cue_texts):
            return cue_texts
        cue_count += 1
    # Words too long to split evenly, which speech does not have. Fill cue after cue.
    return [
        " ".join(wrapped_lines[index : index + MAXIMUM_LINES_PER_CUE])
        for index in range(0, len(wrapped_lines), MAXIMUM_LINES_PER_CUE)
    ]


def _split_evenly(words: Sequence[str], cue_count: int) -> list[str]:
    """Break the words into cue_count texts of similar length, after punctuation if possible."""
    total_characters = sum(len(word) + 1 for word in words)
    cue_texts: list[str] = []
    first_word = 0
    for cue_number in range(1, cue_count):
        last_word = _last_word_before_break(
            words,
            first_word,
            # Every later cue still needs a word of its own.
            last_possible_word=len(words) - 1 - (cue_count - cue_number),
            even_break_characters=total_characters * cue_number / cue_count,
        )
        cue_texts.append(" ".join(words[first_word : last_word + 1]))
        first_word = last_word + 1
    cue_texts.append(" ".join(words[first_word:]))
    return cue_texts


def _last_word_before_break(
    words: Sequence[str], first_word: int, last_possible_word: int, even_break_characters: float
) -> int:
    """The word to break after: the one that ends nearest to where an even split would break."""
    # For each word: how many characters the text has up to the break after it.
    characters_before_break = list(itertools.accumulate(len(word) + 1 for word in words))

    def distance_from_even_break(word: int) -> float:
        distance = abs(characters_before_break[word] - even_break_characters)
        if words[word].endswith(BREAK_PUNCTUATION):
            distance -= PUNCTUATION_BREAK_BONUS_CHARACTERS
        return distance

    return min(range(first_word, last_possible_word + 1), key=distance_from_even_break)


def _fits_in_one_cue(text: str) -> bool:
    return len(textwrap.wrap(text, width=MAXIMUM_LINE_CHARACTERS)) <= MAXIMUM_LINES_PER_CUE


def _balance_lines(text: str) -> tuple[str, ...]:
    """Break text into two lines of similar length, because a lone last word reads badly."""
    if len(text) <= MAXIMUM_LINE_CHARACTERS:
        return (text,)
    candidates = [
        (text[:index], text[index + 1 :])
        for index, character in enumerate(text)
        if character == " "
    ]
    fitting = [
        (first, second)
        for first, second in candidates
        if len(first) <= MAXIMUM_LINE_CHARACTERS and len(second) <= MAXIMUM_LINE_CHARACTERS
    ]
    if not fitting:
        return tuple(textwrap.wrap(text, width=MAXIMUM_LINE_CHARACTERS))
    return min(fitting, key=lambda lines: abs(len(lines[0]) - len(lines[1])))


def _give_reading_time(cues: Sequence[Cue]) -> list[Cue]:
    """Keep short cues up long enough to read, without running into the next cue."""
    timed: list[Cue] = []
    for index, cue in enumerate(cues):
        reading_seconds = max(
            MINIMUM_CUE_SECONDS, cue.character_count / READING_CHARACTERS_PER_SECOND
        )
        end_seconds = max(cue.end_seconds, cue.start_seconds + reading_seconds)
        if index + 1 < len(cues):
            latest_end = cues[index + 1].start_seconds - GAP_BETWEEN_CUES_SECONDS
            end_seconds = max(min(end_seconds, latest_end), cue.start_seconds)
        timed.append(replace(cue, end_seconds=end_seconds))
    return timed


def _render_srt(cues: Sequence[Cue], position: SubtitlePosition) -> str:
    # {\an8} is the SubRip tag for top centre. Bottom centre is the default and needs no tag.
    position_tag = "{\\an8}" if position is SubtitlePosition.TOP else ""
    blocks = [
        f"{number}\n"
        f"{_srt_timestamp(cue.start_seconds)} --> {_srt_timestamp(cue.end_seconds)}\n"
        f"{position_tag}{'\n'.join(cue.lines)}\n"
        for number, cue in enumerate(cues, start=1)
    ]
    return "\n".join(blocks)


def _render_ass(cues: Sequence[Cue], position: SubtitlePosition) -> str:
    # ASS numbers alignment like a numeric keypad: 8 is top centre, 2 is bottom centre.
    alignment = 8 if position is SubtitlePosition.TOP else 2
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {CANVAS_WIDTH}
PlayResY: {CANVAS_HEIGHT}
WrapStyle: 2
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Arial,{FONT_SIZE},&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,{alignment},{SIDE_MARGIN},{SIDE_MARGIN},{VERTICAL_MARGIN},1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""  # noqa: E501
    events = [
        f"Dialogue: 0,{_ass_timestamp(cue.start_seconds)},{_ass_timestamp(cue.end_seconds)},"
        f"Default,,0,0,0,,{'\\N'.join(_escape_ass(line) for line in cue.lines)}\n"
        for cue in cues
    ]
    return header + "".join(events)


def _escape_ass(line: str) -> str:
    """Braces start a formatting block in ASS, so text must not contain them."""
    return line.replace("{", "(").replace("}", ")")


def _srt_timestamp(seconds: float) -> str:
    milliseconds = round(seconds * 1000)
    hours, remainder = divmod(milliseconds, 3_600_000)
    minutes, remainder = divmod(remainder, 60_000)
    whole_seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{whole_seconds:02},{milliseconds:03}"


def _ass_timestamp(seconds: float) -> str:
    centiseconds = round(seconds * 100)
    hours, remainder = divmod(centiseconds, 360_000)
    minutes, remainder = divmod(remainder, 6000)
    whole_seconds, centiseconds = divmod(remainder, 100)
    return f"{hours}:{minutes:02}:{whole_seconds:02}.{centiseconds:02}"
