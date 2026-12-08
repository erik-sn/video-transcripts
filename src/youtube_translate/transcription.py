"""German speech to words with timestamps."""

import bisect
import itertools
import threading
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Protocol

import numpy
from faster_whisper import WhisperModel
from faster_whisper.vad import VadOptions, get_speech_timestamps

from youtube_translate.media import SAMPLE_RATE, Audio
from youtube_translate.utterances import Word

DEFAULT_MODEL = "large-v3-turbo"
# Two of Whisper's 30 second windows. Small pieces keep every thread busy to the end.
PIECE_SPEECH_SECONDS = 60.0

SampleSpan = tuple[int, int]


class Transcriber(Protocol):
    def transcribe(
        self, audio: Audio, on_progress: Callable[[float, float], None]
    ) -> list[Word]: ...


class ThreadTime:
    """How far along pieces that run side by side are, measured in thread time.

    Counting finished pieces would mislead. When the first piece finishes, the pieces that
    started with it are nearly done too, and going by one finished piece out of fifty put
    the time left at a day instead of half an hour.
    """

    def __init__(
        self, speech_seconds_of_piece: Sequence[float], clock: Callable[[], float] = time.monotonic
    ) -> None:
        self._speech_seconds_of_piece = speech_seconds_of_piece
        self._clock = clock
        self._lock = threading.Lock()
        self._started_at: dict[int, float] = {}
        self._finished_pieces = 0
        self._finished_thread_seconds = 0.0
        self._finished_speech_seconds = 0.0

    def start(self, piece_number: int) -> None:
        with self._lock:
            self._started_at[piece_number] = self._clock()

    def finish(self, piece_number: int) -> None:
        with self._lock:
            self._finished_thread_seconds += self._clock() - self._started_at.pop(piece_number)
            self._finished_speech_seconds += self._speech_seconds_of_piece[piece_number]
            self._finished_pieces += 1

    def spent_and_expected(self) -> tuple[float, float]:
        """Thread seconds spent so far, and what all pieces will take at the pace so far.

        Before a piece has finished there is no pace to go by, and both are zero.
        """
        with self._lock:
            if self._finished_pieces == 0:
                return 0.0, 0.0
            if self._finished_pieces == len(self._speech_seconds_of_piece):
                return self._finished_thread_seconds, self._finished_thread_seconds
            thread_seconds_per_speech_second = (
                self._finished_thread_seconds / self._finished_speech_seconds
            )
            now = self._clock()
            # A piece that runs longer than expected does not count for more than itself.
            spent_on_running = sum(
                min(
                    now - started_at,
                    self._speech_seconds_of_piece[piece_number] * thread_seconds_per_speech_second,
                )
                for piece_number, started_at in self._started_at.items()
            )
            expected = sum(self._speech_seconds_of_piece) * thread_seconds_per_speech_second
            return self._finished_thread_seconds + spent_on_running, expected


class GermanTranscriber:
    """Transcribes German with Whisper on the CPU.

    It expects audio in which only the streamer speaks. English game dialogue comes out
    translated into German, see youtube_translate.speech.

    Only the speech is transcribed: the stretches of speech are joined, without the silence
    between them, into pieces that are transcribed in parallel, one thread each. Whisper's
    encoder hardly gets faster with more threads, so many pieces at once is what uses the
    whole CPU.
    """

    def __init__(self, model_name: str, cpu_threads: int) -> None:
        self._cpu_threads = cpu_threads
        self._model = WhisperModel(
            model_name,
            device="cpu",
            compute_type="int8",
            cpu_threads=1,
            num_workers=cpu_threads,
        )

    def transcribe(self, audio: Audio, on_progress: Callable[[float, float], None]) -> list[Word]:
        """Every word with its start and end time.

        on_progress is called with the thread time spent so far and the thread time the whole
        audio is expected to take, both in seconds.
        """
        speech = [
            (int(span["start"]), int(span["end"]))
            for span in get_speech_timestamps(audio, VadOptions())
        ]
        pieces = group_speech_into_pieces(speech, round(PIECE_SPEECH_SECONDS * SAMPLE_RATE))
        thread_time = ThreadTime([_speech_seconds(piece) for piece in pieces])
        words_of_piece: dict[int, list[Word]] = {}
        with ThreadPoolExecutor(max_workers=self._cpu_threads) as pool:
            piece_number_of = {
                pool.submit(
                    self._transcribe_piece, audio, piece, piece_number, thread_time
                ): piece_number
                for piece_number, piece in enumerate(pieces)
            }
            for finished in as_completed(piece_number_of):
                words_of_piece[piece_number_of[finished]] = finished.result()
                on_progress(*thread_time.spent_and_expected())
        return [
            word for piece_number in range(len(pieces)) for word in words_of_piece[piece_number]
        ]

    def _transcribe_piece(
        self, audio: Audio, piece: Sequence[SampleSpan], piece_number: int, thread_time: ThreadTime
    ) -> list[Word]:
        thread_time.start(piece_number)
        joined_speech = numpy.concatenate(
            [audio[start_sample:end_sample] for start_sample, end_sample in piece]
        )
        segments, _ = self._model.transcribe(
            joined_speech,
            language="de",
            task="transcribe",
            word_timestamps=True,
            # The silence is already gone, see place_in_recording for why it is done here.
            vad_filter=False,
            # Each window starts fresh, so that one misheard phrase cannot repeat down the stream.
            condition_on_previous_text=False,
        )
        heard = [
            Word(start_seconds=word.start, end_seconds=word.end, text=word.word.strip())
            for segment in segments
            for word in segment.words or []
            if word.word.strip()
        ]
        thread_time.finish(piece_number)
        return place_in_recording(heard, piece)


def _speech_seconds(piece: Sequence[SampleSpan]) -> float:
    return sum(end_sample - start_sample for start_sample, end_sample in piece) / SAMPLE_RATE


def group_speech_into_pieces(
    speech: Sequence[SampleSpan], piece_speech_samples: int
) -> list[list[SampleSpan]]:
    """Group neighbouring stretches of speech into pieces with enough speech to be worth a thread.

    A piece is made of whole stretches of speech, so no word is cut in two.
    """
    pieces: list[list[SampleSpan]] = []
    piece: list[SampleSpan] = []
    speech_samples = 0
    for start_sample, end_sample in speech:
        piece.append((start_sample, end_sample))
        speech_samples += end_sample - start_sample
        if speech_samples >= piece_speech_samples:
            pieces.append(piece)
            piece = []
            speech_samples = 0
    if piece:
        pieces.append(piece)
    return pieces


def place_in_recording(words: Sequence[Word], speech: Sequence[SampleSpan]) -> list[Word]:
    """Give words timed against joined-up speech their times in the recording.

    A word belongs to the stretch of speech it ends in. Whisper often starts the first word
    after a join a little too early, before the join, but it does not end a word too late.
    faster-whisper's own silence filter goes by the middle of a word instead. That put the
    first word of a sentence at the end of the sentence before it, many seconds too early.
    """
    lengths = [(end_sample - start_sample) / SAMPLE_RATE for start_sample, end_sample in speech]
    joined_ends = list(itertools.accumulate(lengths))
    last_stretch = len(speech) - 1
    placed: list[Word] = []
    for word in words:
        stretch = min(bisect.bisect_left(joined_ends, word.end_seconds), last_stretch)
        stretch_start_seconds = speech[stretch][0] / SAMPLE_RATE
        stretch_end_seconds = speech[stretch][1] / SAMPLE_RATE
        joined_start = joined_ends[stretch] - lengths[stretch]
        placed.append(
            Word(
                start_seconds=stretch_start_seconds + max(word.start_seconds - joined_start, 0.0),
                end_seconds=min(
                    stretch_start_seconds + word.end_seconds - joined_start, stretch_end_seconds
                ),
                text=word.text,
            )
        )
    return placed
