"""German to English translation of utterances, with a model that runs on this machine."""

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Protocol

import ctranslate2
import sentencepiece
from huggingface_hub import snapshot_download

from youtube_translate.storage import write_text_whole
from youtube_translate.utterances import Utterance

# Helsinki-NLP's Opus-MT German to English model, converted for CTranslate2.
# Larger models translated slang a little better on the sample stream, but took 6 to 60 times
# as long on a CPU, and the better ones do not allow commercial use.
MODEL_REPOSITORY = "gaudi/opus-mt-de-en-ctranslate2"
# Pinned, so that every machine translates with the same weights.
MODEL_REVISION = "7134d80efb6dbc284567cbeb55a517dc2974f722"
END_OF_SENTENCE = "</s>"
BEAM_SIZE = 4
SAVE_EVERY_TRANSLATIONS = 20
# A sentence ends at its punctuation only when a space follows, so "3.50" stays whole.
SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?…])\s+")


class Translator(Protocol):
    def translate(self, german_text: str) -> str: ...


class OpusTranslator:
    """Translates one German sentence at a time with Opus-MT on the CPU."""

    def __init__(self, cpu_threads: int) -> None:
        directory = Path(snapshot_download(MODEL_REPOSITORY, revision=MODEL_REVISION))
        self._model = ctranslate2.Translator(
            str(directory), device="cpu", compute_type="int8", intra_threads=cpu_threads
        )
        self._german_pieces = sentencepiece.SentencePieceProcessor(
            model_file=str(directory / "source.spm")
        )
        self._english_pieces = sentencepiece.SentencePieceProcessor(
            model_file=str(directory / "target.spm")
        )

    def translate(self, german_text: str) -> str:
        pieces = [*self._german_pieces.encode(german_text, out_type=str), END_OF_SENTENCE]
        (result,) = self._model.translate_batch([pieces], beam_size=BEAM_SIZE)
        return str(self._english_pieces.decode(result.hypotheses[0]))


def translate_utterances(
    utterances: Sequence[Utterance],
    translator: Translator,
    translations_path: Path,
    on_progress: Callable[[int, int], None],
) -> list[Utterance]:
    """Replace each utterance's German text with English.

    Sentences are translated one at a time, because translation models drop sentences when
    given several at once. Translations are saved to translations_path as they are made, so
    an interrupted run picks up where it stopped and a repeated sentence is translated once.
    Correct a translation by editing that file and running again.
    """
    translations = _load_translations(translations_path)
    translated: list[Utterance] = []
    unsaved = 0
    for index, utterance in enumerate(utterances, start=1):
        english_sentences: list[str] = []
        for german_sentence in split_into_sentences(utterance.text):
            if german_sentence not in translations:
                translations[german_sentence] = translator.translate(german_sentence)
                unsaved += 1
            english_sentences.append(translations[german_sentence])
        if unsaved >= SAVE_EVERY_TRANSLATIONS:
            _save_translations(translations, translations_path)
            unsaved = 0
        translated.append(replace(utterance, text=" ".join(english_sentences)))
        on_progress(index, len(utterances))
    _save_translations(translations, translations_path)
    return translated


def split_into_sentences(text: str) -> list[str]:
    return [sentence for sentence in SENTENCE_BOUNDARY.split(text.strip()) if sentence]


def _load_translations(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return {str(german): str(english) for german, english in loaded.items()}


def _save_translations(translations: dict[str, str], path: Path) -> None:
    write_text_whole(path, json.dumps(translations, ensure_ascii=False, indent=1))
