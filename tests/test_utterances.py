import pytest

from youtube_translate.utterances import (
    MAXIMUM_JOINED_CHARACTERS,
    Utterance,
    Word,
    group_words_into_utterances,
)


def words_spoken_evenly(
    text: str, start_seconds: float, seconds_per_word: float = 0.3
) -> list[Word]:
    """Words spoken back to back, each taking the same time."""
    return [
        Word(
            start_seconds=start_seconds + index * seconds_per_word,
            end_seconds=start_seconds + (index + 1) * seconds_per_word,
            text=text_of_word,
        )
        for index, text_of_word in enumerate(text.split())
    ]


def test_words_of_one_sentence_become_one_utterance_timed_by_its_words() -> None:
    words = words_spoken_evenly("Als nächstes gehen wir einkaufen.", start_seconds=11.0)

    utterances = group_words_into_utterances(words)

    assert len(utterances) == 1
    assert utterances[0].text == "Als nächstes gehen wir einkaufen."
    assert utterances[0].start_seconds == 11.0
    assert utterances[0].end_seconds == words[-1].end_seconds


def test_a_long_pause_ends_the_utterance_mid_sentence() -> None:
    words = [
        *words_spoken_evenly("Oh, kann man", start_seconds=5.0),
        *words_spoken_evenly("den Hintergrund ändern?", start_seconds=12.0),
    ]

    utterances = group_words_into_utterances(words)

    assert [utterance.text for utterance in utterances] == [
        "Oh, kann man",
        "den Hintergrund ändern?",
    ]
    assert utterances[1].start_seconds == 12.0


def test_short_sentences_in_one_breath_are_joined() -> None:
    words = words_spoken_evenly(
        "Ich fahr voll ordentlich. Für GTA-Verhältnisse.", start_seconds=0.0
    )

    utterances = group_words_into_utterances(words)

    assert [utterance.text for utterance in utterances] == [
        "Ich fahr voll ordentlich. Für GTA-Verhältnisse."
    ]


def test_sentences_are_not_joined_beyond_one_subtitle_of_text() -> None:
    first = "Damit haben wir jetzt gerade eben wirklich unsere ganze Seele verkauft."
    second = "Und das finde ich ehrlich gesagt überhaupt nicht so richtig schön."
    assert len(first) + 1 + len(second) > MAXIMUM_JOINED_CHARACTERS
    words = words_spoken_evenly(f"{first} {second}", start_seconds=0.0)

    utterances = group_words_into_utterances(words)

    assert [utterance.text for utterance in utterances] == [first, second]


def test_sentences_separated_by_a_pause_are_not_joined() -> None:
    words = [
        *words_spoken_evenly("Okay.", start_seconds=1.0),
        *words_spoken_evenly("Klar.", start_seconds=6.0),
    ]

    utterances = group_words_into_utterances(words)

    assert [utterance.text for utterance in utterances] == ["Okay.", "Klar."]


def test_an_utterance_of_only_filler_sounds_is_dropped() -> None:
    words = [
        *words_spoken_evenly("Ähm... Hm.", start_seconds=1.0),
        *words_spoken_evenly("Alles klar.", start_seconds=8.0),
    ]

    utterances = group_words_into_utterances(words)

    assert utterances == [Utterance(8.0, 8.6, "Alles klar.")]


def test_a_filler_inside_a_sentence_is_kept() -> None:
    words = words_spoken_evenly("Das ist, ähm, schwierig.", start_seconds=0.0)

    utterances = group_words_into_utterances(words)

    assert [utterance.text for utterance in utterances] == ["Das ist, ähm, schwierig."]


@pytest.mark.parametrize(
    "credit",
    [
        "Untertitelung des ZDF, 2020",
        "Untertitel im Auftrag des ZDF für funk, 2017",
        "Untertitel der Amara.org-Community",
        "Untertitel von Stephanie Geiges",
        "Untertitelung.",
        "Copyright WDR 2021",
        "SWR 2020",
    ],
)
def test_a_subtitle_credit_that_whisper_made_up_is_dropped(credit: str) -> None:
    words = [
        *words_spoken_evenly("Hey!", start_seconds=1.0),
        *words_spoken_evenly(credit, start_seconds=1.4),
        *words_spoken_evenly("Instinkt, oder?", start_seconds=8.0),
    ]

    utterances = group_words_into_utterances(words)

    assert [utterance.text for utterance in utterances] == ["Hey!", "Instinkt, oder?"]


@pytest.mark.parametrize(
    "sentence",
    ["Die Untertitel sind auf Deutsch.", "Untertitel brauche ich nicht.", "Das ZDF war 2020 da."],
)
def test_talk_about_subtitles_or_television_is_kept(sentence: str) -> None:
    words = words_spoken_evenly(sentence, start_seconds=0.0)

    utterances = group_words_into_utterances(words)

    assert [utterance.text for utterance in utterances] == [sentence]


def test_no_words_give_no_utterances() -> None:
    assert group_words_into_utterances([]) == []
