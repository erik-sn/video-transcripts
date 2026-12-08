"""Command line: a video URL or media file in, an English subtitle file out."""

import argparse
import os
import shlex
import sys
from collections.abc import Sequence
from pathlib import Path

from youtube_translate.media import download_audio, download_video, is_url, video_identifier
from youtube_translate.pipeline import Models, generate_subtitles
from youtube_translate.speech import WhisperSpokenLanguageDetector
from youtube_translate.subtitles import SubtitleFormat, SubtitlePosition
from youtube_translate.transcription import DEFAULT_MODEL, GermanTranscriber
from youtube_translate.translation import OpusTranslator
from youtube_translate.voice import WeSpeakerVoiceEmbedder


def main(arguments: Sequence[str] | None = None) -> int:
    options = _parser().parse_args(arguments)
    subtitle_format = SubtitleFormat(options.subtitle_format)
    subtitle_position = SubtitlePosition(options.subtitle_position)

    if is_url(options.source):
        name = video_identifier(options.source)
        working_directory = options.output_directory / name
        working_directory.mkdir(parents=True, exist_ok=True)
        video_path: Path | None = None
        if options.download_video:
            # The video file has the audio in it, so the audio is not downloaded on its own.
            video_path = download_video(
                options.source, working_directory, options.maximum_video_height
            )
            audio_path = video_path
        else:
            audio_path = download_audio(options.source, working_directory)
    else:
        video_path = Path(options.source)
        if not video_path.is_file():
            print(f"{video_path} is not a file", file=sys.stderr)
            return 1
        audio_path = video_path
        working_directory = options.output_directory / video_path.stem
        working_directory.mkdir(parents=True, exist_ok=True)

    subtitle_path = working_directory / f"{working_directory.name}.{subtitle_format.value}"
    generate_subtitles(
        audio_path=audio_path,
        working_directory=working_directory,
        subtitle_path=subtitle_path,
        subtitle_format=subtitle_format,
        subtitle_position=subtitle_position,
        models=Models(
            load_language_detector=lambda: WhisperSpokenLanguageDetector(options.cpu_threads),
            load_voice_embedder=lambda: WeSpeakerVoiceEmbedder(options.cpu_threads),
            load_transcriber=lambda: GermanTranscriber(options.whisper_model, options.cpu_threads),
            load_translator=lambda: OpusTranslator(options.cpu_threads),
        ),
    )
    if video_path is not None:
        command = shlex.join(["vlc", str(video_path), "--sub-file", str(subtitle_path)])
        print(f"watch it with: {command}")
    return 0


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="youtube-translate",
        description=(
            "Write English subtitles for the German speech in a stream recording. "
            "English game dialogue is left alone. Everything runs on this machine."
        ),
    )
    parser.add_argument("source", help="video URL, or path to a video or audio file")
    parser.add_argument(
        "--output-directory",
        type=Path,
        default=Path("output"),
        help="where each video gets its own directory (default: %(default)s)",
    )
    parser.add_argument(
        "--download-video",
        action="store_true",
        help="also download the video, so it can be watched with the subtitles",
    )
    parser.add_argument(
        "--maximum-video-height",
        type=int,
        default=1080,
        help="tallest video to download, in pixels (default: %(default)s)",
    )
    parser.add_argument(
        "--subtitle-format",
        choices=[subtitle_format.value for subtitle_format in SubtitleFormat],
        default=SubtitleFormat.ASS.value,
        help="ass keeps its position in every player (default: %(default)s)",
    )
    parser.add_argument(
        "--subtitle-position",
        choices=[position.value for position in SubtitlePosition],
        default=SubtitlePosition.TOP.value,
        help="top stays clear of the game's own subtitles (default: %(default)s)",
    )
    parser.add_argument(
        "--whisper-model",
        default=DEFAULT_MODEL,
        help="Whisper model that transcribes the German (default: %(default)s)",
    )
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=os.cpu_count() or 1,
        help="threads the models may use (default: all, %(default)s here)",
    )
    return parser
