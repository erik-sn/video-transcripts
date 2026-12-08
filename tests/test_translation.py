import json
from pathlib import Path

from youtube_translate.translation import split_into_sentences, translate_utterances
from youtube_translate.utterances import Utterance


class RecordingTranslator:
    """Stands in for the model: upper-cases the text and remembers what it was asked."""

    def __init__(self) -> None:
        self.requests: list[str] = []

    def translate(self, german_text: str) -> str:
        self.requests.append(german_text)
        return german_text.upper()


def ignore_progress(done: int, total: int) -> None:
    pass


def test_text_is_replaced_and_timing_is_kept(tmp_path: Path) -> None:
    utterances = [Utterance(1.0, 2.0, "Alles klar."), Utterance(5.0, 6.5, "Na klar.")]

    translated = translate_utterances(
        utterances, RecordingTranslator(), tmp_path / "translations.json", ignore_progress
    )

    assert translated == [Utterance(1.0, 2.0, "ALLES KLAR."), Utterance(5.0, 6.5, "NA KLAR.")]


def test_a_repeated_phrase_is_translated_once(tmp_path: Path) -> None:
    translator = RecordingTranslator()
    utterances = [Utterance(1.0, 2.0, "Okay."), Utterance(5.0, 6.0, "Okay.")]

    translated = translate_utterances(
        utterances, translator, tmp_path / "translations.json", ignore_progress
    )

    assert translator.requests == ["Okay."]
    assert [utterance.text for utterance in translated] == ["OKAY.", "OKAY."]


def test_a_second_run_reuses_saved_translations(tmp_path: Path) -> None:
    translations_path = tmp_path / "translations.json"
    utterances = [Utterance(1.0, 2.0, "Alles klar.")]
    translate_utterances(utterances, RecordingTranslator(), translations_path, ignore_progress)
    second_translator = RecordingTranslator()

    translated = translate_utterances(
        [*utterances, Utterance(3.0, 4.0, "Na klar.")],
        second_translator,
        translations_path,
        ignore_progress,
    )

    assert second_translator.requests == ["Na klar."]
    assert [utterance.text for utterance in translated] == ["ALLES KLAR.", "NA KLAR."]


def test_a_saved_translation_can_be_corrected_by_hand(tmp_path: Path) -> None:
    translations_path = tmp_path / "translations.json"
    translations_path.write_text(
        json.dumps({"Danke für die Sub Gifts.": "Thanks for the gifted subs."}), encoding="utf-8"
    )

    translated = translate_utterances(
        [Utterance(1.0, 2.0, "Danke für die Sub Gifts.")],
        RecordingTranslator(),
        translations_path,
        ignore_progress,
    )

    assert [utterance.text for utterance in translated] == ["Thanks for the gifted subs."]


def test_progress_is_reported_for_every_utterance(tmp_path: Path) -> None:
    reported: list[tuple[int, int]] = []
    utterances = [Utterance(1.0, 2.0, "Eins."), Utterance(3.0, 4.0, "Zwei.")]

    translate_utterances(
        utterances,
        RecordingTranslator(),
        tmp_path / "translations.json",
        lambda done, total: reported.append((done, total)),
    )

    assert reported == [(1, 2), (2, 2)]


def test_each_sentence_of_an_utterance_is_translated_on_its_own(tmp_path: Path) -> None:
    translator = RecordingTranslator()

    translated = translate_utterances(
        [Utterance(1.0, 4.0, "Oh! Sie haben dich! Lucia ist im Gefängnis, was?")],
        translator,
        tmp_path / "translations.json",
        ignore_progress,
    )

    assert translator.requests == ["Oh!", "Sie haben dich!", "Lucia ist im Gefängnis, was?"]
    assert translated == [Utterance(1.0, 4.0, "OH! SIE HABEN DICH! LUCIA IST IM GEFÄNGNIS, WAS?")]


def test_a_number_with_a_decimal_point_is_not_a_sentence_boundary() -> None:
    assert split_into_sentences("Das kostet 3.50 Euro. Krass...") == [
        "Das kostet 3.50 Euro.",
        "Krass...",
    ]
