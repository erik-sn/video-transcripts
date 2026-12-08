"""Recognising a voice, so that the streamer is kept when a sentence sounds English.

Streamers mix English into their German: "Damn, die Grafik ist crazy". Language detection
calls that English and it would get no subtitle. The voice gives the streamer away: every
stretch of speech is compared with the voice that speaks the stream's German.
"""

from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from typing import Protocol

import kaldi_native_fbank
import numpy
import onnxruntime
from huggingface_hub import hf_hub_download
from numpy.typing import NDArray

from youtube_translate.media import SAMPLE_RATE, Audio

# WeSpeaker's ResNet34 speaker model, as exported to ONNX by its authors.
MODEL_REPOSITORY = "Wespeaker/wespeaker-voxceleb-resnet34-LM"
MODEL_FILE = "voxceleb_resnet34_LM.onnx"
# Pinned, so that every machine compares voices with the same weights.
MODEL_REVISION = "f0c48c298fd835726c27956a5d617bad7115627e"
MEL_BINS = 80
# The model cannot say anything about less than a tenth of a second.
MINIMUM_FRAMES = 10

# A voice as a direction: a vector of length one. Two clips of the same speaker point the
# same way, so their dot product is near one. For different speakers it is near zero.
Voice = NDArray[numpy.float32]


class VoiceEmbedder(Protocol):
    def embed_each(self, clips: Sequence[Audio]) -> Iterator[Voice]:
        """The voice in each clip, in the order of the clips."""
        ...


class WeSpeakerVoiceEmbedder:
    """Describes voices with WeSpeaker on the CPU, several clips at a time."""

    def __init__(self, cpu_threads: int) -> None:
        self._cpu_threads = cpu_threads
        options = onnxruntime.SessionOptions()
        # One thread per clip. The clips run in parallel instead.
        options.intra_op_num_threads = 1
        self._session = onnxruntime.InferenceSession(
            hf_hub_download(MODEL_REPOSITORY, MODEL_FILE, revision=MODEL_REVISION),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )

    def embed_each(self, clips: Sequence[Audio]) -> Iterator[Voice]:
        with ThreadPoolExecutor(max_workers=self._cpu_threads) as pool:
            yield from pool.map(self._embed, clips)

    def _embed(self, clip: Audio) -> Voice:
        features = filter_bank_features(clip)
        if len(features) < MINIMUM_FRAMES:
            return numpy.zeros(0, dtype=numpy.float32)
        (embeddings,) = self._session.run(["embs"], {"feats": features[numpy.newaxis]})
        return _unit_length(embeddings[0])


def similarity_to_shared_voice(
    voices: Sequence[Voice], is_reference: Sequence[bool], weights: Sequence[float]
) -> list[float]:
    """How much each voice resembles the average of the reference voices, from -1 to 1.

    The average is weighted, so that long clips count for more than short ones.
    Without a reference voice nothing resembles it: every similarity is zero.
    """
    references = [
        voice * weight
        for voice, reference, weight in zip(voices, is_reference, weights, strict=True)
        if reference and voice.size
    ]
    if not references:
        return [0.0] * len(voices)
    shared_voice = _unit_length(numpy.sum(references, axis=0))
    return [float(voice @ shared_voice) if voice.size else 0.0 for voice in voices]


def filter_bank_features(clip: Audio) -> NDArray[numpy.float32]:
    """The features WeSpeaker was trained on: Kaldi filter banks with their mean removed.

    One row of MEL_BINS values for every hundredth of a second.
    """
    options = kaldi_native_fbank.FbankOptions()
    options.frame_opts.dither = 0.0
    options.frame_opts.samp_freq = SAMPLE_RATE
    options.frame_opts.window_type = "hamming"
    options.mel_opts.num_bins = MEL_BINS
    filter_bank = kaldi_native_fbank.OnlineFbank(options)
    # Kaldi expects samples in the 16 bit integer range.
    filter_bank.accept_waveform(SAMPLE_RATE, (clip * 32768.0).tolist())
    filter_bank.input_finished()
    if filter_bank.num_frames_ready == 0:
        return numpy.zeros((0, MEL_BINS), dtype=numpy.float32)
    frames = numpy.stack(
        [filter_bank.get_frame(index) for index in range(filter_bank.num_frames_ready)]
    )
    centred: NDArray[numpy.float32] = (frames - frames.mean(axis=0, keepdims=True)).astype(
        numpy.float32
    )
    return centred


def _unit_length(vector: NDArray[numpy.float32]) -> Voice:
    length = float(numpy.linalg.norm(vector))
    if length == 0.0:
        return vector.astype(numpy.float32)
    scaled: Voice = (vector / length).astype(numpy.float32)
    return scaled
