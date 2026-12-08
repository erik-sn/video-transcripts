"""Writing the files a run saves between stages."""

from pathlib import Path


def write_text_whole(path: Path, text: str) -> None:
    """Write a file so that an interrupted write leaves the old content, not half of the new."""
    partial_path = path.with_name(path.name + ".partial")
    partial_path.write_text(text, encoding="utf-8")
    partial_path.replace(path)
