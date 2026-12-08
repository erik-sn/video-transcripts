"""The whole program on a real recording, with the real models.

Recordings are third-party content and are not in the repository, so the test is opt-in:
`just test-end-to-end path/to/recording`. Any media file with German speech works.
"""

import os
import re
from pathlib import Path

import pytest

from youtube_translate.cli import main
from youtube_translate.subtitles import MAXIMUM_LINE_CHARACTERS

SAMPLE_VARIABLE = "YOUTUBE_TRANSLATE_SAMPLE"
SRT_TIMING = re.compile(r"^(\d\d):(\d\d):(\d\d),(\d\d\d) --> (\d\d):(\d\d):(\d\d),(\d\d\d)$")
# Words common enough to turn up within a few sentences of one language and never in the other.
GERMAN_ONLY_WORDS = re.compile(r"\b(ich|nicht|und)\b", re.IGNORECASE)
ENGLISH_ONLY_WORDS = re.compile(r"\b(the|you|and)\b", re.IGNORECASE)


@pytest.mark.end_to_end
def test_a_recording_with_german_speech_gets_english_subtitles(tmp_path: Path) -> None:
    sample = os.environ.get(SAMPLE_VARIABLE)
    if not sample:
        pytest.skip(f"set {SAMPLE_VARIABLE} to a media file with German speech")
    name = Path(sample).stem

    exit_code = main([sample, "--output-directory", str(tmp_path), "--subtitle-format", "srt"])

    assert exit_code == 0
    subtitles = (tmp_path / name / f"{name}.srt").read_text(encoding="utf-8")
    print(subtitles)
    blocks = [block.splitlines() for block in subtitles.strip().split("\n\n")]
    assert len(blocks) >= 1
    previous_end = 0
    for _number, timing, *text_lines in blocks:
        match = SRT_TIMING.match(timing)
        assert match, timing
        hours, minutes, seconds, milliseconds, *end = (int(group) for group in match.groups())
        start = ((hours * 60 + minutes) * 60 + seconds) * 1000 + milliseconds
        assert start >= previous_end, f"subtitle at {timing} overlaps the one before it"
        previous_end = ((end[0] * 60 + end[1]) * 60 + end[2]) * 1000 + end[3]
        assert 1 <= len(text_lines) <= 2
        assert all(len(line) <= MAXIMUM_LINE_CHARACTERS + len("{\\an8}") for line in text_lines)
    assert not GERMAN_ONLY_WORDS.search(subtitles), "German was left untranslated"
    assert ENGLISH_ONLY_WORDS.search(subtitles), "the subtitles are not English"
