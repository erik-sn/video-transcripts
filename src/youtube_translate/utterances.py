"""Utterances: what gets translated and shown as one subtitle.

Whisper's own segments are timed loosely and break mid-sentence, so utterances are rebuilt
from its word timestamps: whole sentences, split at pauses.
"""

import re
from collections.abc import Sequence
from dataclasses import dataclass

# A longer silence between two words ends the utterance, even mid-sentence.
MAXIMUM_PAUSE_SECONDS = 1.0
# About one subtitle of two lines. Sentences are joined up to this length.
MAXIMUM_JOINED_CHARACTERS = 80
SENTENCE_ENDINGS = (".", "!", "?", "…")
# Sounds Whisper writes down that carry no meaning. An utterance of only these is dropped.
FILLERS = frozenset({"äh", "ähm", "eh", "hm", "hmm", "mh", "mhm", "öh", "öhm"})
# Whisper learned German from subtitled television. On noise it writes the credit those
# subtitles ended with, such as "Untertitelung des ZDF, 2020". A sentence that is only such
# a credit is dropped, because nobody says it on a stream.
CREDITED_FOR_SUBTITLES = "Amara|ARD|BR|funk|MDR|NDR|Stephanie Geiges|SWR|WDR|ZDF"
SUBTITLE_CREDIT = re.compile(
    rf"Untertitel(ung)?\b.*\b({CREDITED_FOR_SUBTITLES})\b.*"
    rf"|Untertitelung\.?"
    rf"|(Copyright )?({CREDITED_FOR_SUBTITLES}),? \d{{4}}\.?"
)


@dataclass(frozen=True)
class Word:
    start_seconds: float
    end_seconds: float
    text: str


@dataclass(frozen=True)
class Utterance:
    start_seconds: float
    end_seconds: float
    text: str


def group_words_into_utterances(words: Sequence[Word]) -> list[Utterance]:
    """Group words into sentences, then join short neighbouring sentences."""
    sentences = [_utterance_from_words(sentence) for sentence in _split_into_sentences(words)]
    spoken = [
        sentence
        for sentence in sentences
        if not _is_only_fillers(sentence.text) and not _is_subtitle_credit(sentence.text)
    ]
    return _join_short_neighbours(spoken)


def _split_into_sentences(words: Sequence[Word]) -> list[list[Word]]:
    sentences: list[list[Word]] = []
    current: list[Word] = []
    for word in words:
        if current and _ends_sentence(current[-1], word):
            sentences.append(current)
            current = []
        current.append(word)
    if current:
        sentences.append(current)
    return sentences


def _ends_sentence(previous: Word, following: Word) -> bool:
    paused = following.start_seconds - previous.end_seconds > MAXIMUM_PAUSE_SECONDS
    return paused or previous.text.endswith(SENTENCE_ENDINGS)


def _utterance_from_words(words: Sequence[Word]) -> Utterance:
    return Utterance(
        start_seconds=words[0].start_seconds,
        end_seconds=words[-1].end_seconds,
        text=" ".join(word.text for word in words),
    )


def _is_only_fillers(text: str) -> bool:
    sounds = [word.strip(".,!?…").lower() for word in text.split()]
    return all(sound in FILLERS or not sound for sound in sounds)


def _is_subtitle_credit(text: str) -> bool:
    return SUBTITLE_CREDIT.fullmatch(text) is not None


def _join_short_neighbours(sentences: Sequence[Utterance]) -> list[Utterance]:
    """Join sentences spoken in one breath, so that "Okay. Sure." is one subtitle and not two."""
    utterances: list[Utterance] = []
    for sentence in sentences:
        if utterances and _spoken_in_one_breath(utterances[-1], sentence):
            previous = utterances.pop()
            sentence = Utterance(
                start_seconds=previous.start_seconds,
                end_seconds=sentence.end_seconds,
                text=f"{previous.text} {sentence.text}",
            )
        utterances.append(sentence)
    return utterances


def _spoken_in_one_breath(previous: Utterance, following: Utterance) -> bool:
    paused = following.start_seconds - previous.end_seconds > MAXIMUM_PAUSE_SECONDS
    joined_characters = len(previous.text) + 1 + len(following.text)
    return not paused and joined_characters <= MAXIMUM_JOINED_CHARACTERS
