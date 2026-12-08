"""Getting media onto disk and its audio into memory."""

import subprocess
import sys
from pathlib import Path
from typing import Any

import imageio_ffmpeg
import numpy
import yt_dlp
from numpy.typing import NDArray

# Whisper and the voice activity detector both expect 16 kHz mono.
SAMPLE_RATE = 16_000

Audio = NDArray[numpy.float32]


def is_url(source: str) -> bool:
    return source.startswith(("http://", "https://"))


def video_identifier(url: str) -> str:
    """The site's identifier for the video, used to name its output directory."""
    with yt_dlp.YoutubeDL(_downloader_options()) as downloader:
        information = downloader.extract_info(url, download=False)
    return str(information["id"])


def download_audio(url: str, directory: Path) -> Path:
    """Download the best audio track. A file that is already there is not downloaded again."""
    return _download(
        url,
        {"format": "bestaudio", "outtmpl": str(directory / "audio.%(ext)s")},
    )


def download_video(url: str, directory: Path, maximum_height: int) -> Path:
    """Download video with audio as one MKV file, for watching with the subtitles."""
    return _download(
        url,
        {
            "format": (
                f"bestvideo[height<={maximum_height}]+bestaudio/best[height<={maximum_height}]"
            ),
            "merge_output_format": "mkv",
            "outtmpl": str(directory / "%(id)s.%(ext)s"),
        },
    )


def load_audio(path: Path) -> Audio:
    """Decode a media file's audio to 16 kHz mono samples between -1 and 1.

    The whole track is held in memory, about 230 MB per hour.
    """
    command = [
        imageio_ffmpeg.get_ffmpeg_exe(),
        "-nostdin",
        "-loglevel",
        "error",
        "-i",
        str(path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        str(SAMPLE_RATE),
        "-f",
        "s16le",
        "-",
    ]
    completed = subprocess.run(command, capture_output=True, check=False)
    if completed.returncode != 0:
        error_text = completed.stderr.decode(errors="replace").strip()
        raise RuntimeError(f"ffmpeg could not decode {path}: {error_text}")
    # ffmpeg is asked for 16 bit integers because it only averages the channels for integer
    # output. Asked for floats, it adds them up to 1.4 times the original level.
    samples = numpy.frombuffer(completed.stdout, dtype=numpy.int16)
    if samples.size == 0:
        raise RuntimeError(f"{path} has no audio")
    return samples.astype(numpy.float32) / 32768.0


def _download(url: str, options: dict[str, Any]) -> Path:
    with yt_dlp.YoutubeDL(_downloader_options() | options) as downloader:
        information = downloader.extract_info(url, download=True)
    return Path(information["requested_downloads"][0]["filepath"])


def _downloader_options() -> dict[str, Any]:
    return {
        "noplaylist": True,
        "quiet": True,
        # A progress bar only makes sense on a terminal. In a log it is thousands of lines.
        "noprogress": not sys.stdout.isatty(),
        # YouTube needs a JavaScript runtime to hand out download links. Either one works.
        "js_runtimes": {"deno": {}, "node": {}},
        "ffmpeg_location": imageio_ffmpeg.get_ffmpeg_exe(),
    }
