from pathlib import Path

import pytest

from youtube_translate.storage import write_text_whole


def test_the_file_holds_the_new_text(tmp_path: Path) -> None:
    path = tmp_path / "translations.json"
    path.write_text("old", encoding="utf-8")

    write_text_whole(path, "new")

    assert path.read_text(encoding="utf-8") == "new"
    assert list(tmp_path.iterdir()) == [path]


def test_a_failed_write_leaves_the_old_content(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "translations.json"
    path.write_text("old", encoding="utf-8")

    def fail_halfway(self: Path, text: str, encoding: str) -> int:
        raise OSError("disk full")

    monkeypatch.setattr(Path, "write_text", fail_halfway)

    with pytest.raises(OSError, match="disk full"):
        write_text_whole(path, "new")

    assert path.read_bytes() == b"old"
