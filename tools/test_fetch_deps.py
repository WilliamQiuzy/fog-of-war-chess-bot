"""tools/fetch_deps.py: pinned files only, and nothing unpacked outside its folder.  No network is used.

    python -m pytest -p no:cacheprovider tools/test_fetch_deps.py
"""
from __future__ import annotations

import dataclasses
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

import fetch_deps  # noqa: E402


def _zip(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return buffer.getvalue()


def _pinned(monkeypatch: pytest.MonkeyPatch, name: str, data: bytes) -> None:
    """Make ``data`` the pinned content of the download called ``name``."""
    item = getattr(fetch_deps, name)
    monkeypatch.setattr(fetch_deps, name, dataclasses.replace(item, sha256=hashlib.sha256(data).hexdigest()))


def test_a_local_starter_archive_with_the_pinned_hash_is_unpacked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _zip({"referee.py": b"rules\n", "starters/cpp/bot.cpp": b"int main() {}\n"})
    _pinned(monkeypatch, "STARTER", data)
    local = tmp_path / "starter.zip"
    local.write_bytes(data)
    assert fetch_deps.main(["starter", "--from-file", str(local), "--repo", str(tmp_path / "repo")]) == 0
    assert (tmp_path / "repo/starter/referee.py").read_bytes() == b"rules\n"
    assert (tmp_path / "repo/starter/starters/cpp/bot.cpp").is_file()


def test_a_file_with_another_hash_is_refused_and_nothing_is_written(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    local = tmp_path / "starter.zip"
    local.write_bytes(_zip({"referee.py": b"not the course's\n"}))
    assert fetch_deps.main(["starter", "--from-file", str(local), "--repo", str(tmp_path / "repo")]) == 1
    assert "not the pinned file" in capsys.readouterr().err
    assert not (tmp_path / "repo").exists()


def test_an_archive_that_would_write_outside_its_folder_is_refused(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _zip({"../escape.py": b"x\n"})
    _pinned(monkeypatch, "STARTER", data)
    with pytest.raises(fetch_deps.FetchError, match="unsafe path"):
        fetch_deps.fetch_starter(tmp_path / "repo", _write(tmp_path / "bad.zip", data))
    assert not (tmp_path / "escape.py").exists()


def test_the_engine_files_are_stored_as_they_are_and_a_good_copy_is_kept(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    source, net = b"tarball bytes", b"network bytes"
    _pinned(monkeypatch, "ENGINE_SOURCE", source)
    _pinned(monkeypatch, "ENGINE_NET", net)
    repo = tmp_path / "repo"
    arguments = ["stockfish", "--from-file", str(_write(tmp_path / "sf.tar.gz", source)),
                 "--net-file", str(_write(tmp_path / "net.nnue", net)), "--repo", str(repo)]
    assert fetch_deps.main(arguments) == 0
    assert (repo / fetch_deps.ENGINE_SOURCE.target).read_bytes() == source
    assert (repo / fetch_deps.ENGINE_NET.target).read_bytes() == net

    def no_network(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("a pinned copy on disk must not be downloaded again")

    monkeypatch.setattr(fetch_deps.urllib.request, "urlopen", no_network)
    assert fetch_deps.main(["stockfish", "--repo", str(repo)]) == 0


def test_a_missing_local_file_is_an_error_message_not_a_traceback(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    assert fetch_deps.main(["starter", "--from-file", str(tmp_path / "absent.zip"), "--repo", str(tmp_path)]) == 1
    assert "cannot read" in capsys.readouterr().err


def test_local_copies_go_with_one_target_only(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        fetch_deps.main(["all", "--from-file", str(tmp_path / "x.zip")])
    with pytest.raises(SystemExit):
        fetch_deps.main(["starter", "--net-file", str(tmp_path / "x.nnue")])


def test_a_connection_that_drops_is_an_error_message_not_a_traceback(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    import http.client

    def dropped(*_args: object, **_kwargs: object) -> None:
        raise http.client.IncompleteRead(b"half")

    monkeypatch.setattr(fetch_deps.urllib.request, "urlopen", dropped)
    assert fetch_deps.main(["starter", "--repo", str(tmp_path / "repo")]) == 1
    assert "cannot download" in capsys.readouterr().err


def test_an_unsafe_member_after_safe_ones_stops_the_whole_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    data = _zip({"referee.py": b"rules\n", "/etc/absolute.py": b"x\n"})
    _pinned(monkeypatch, "STARTER", data)
    with pytest.raises(fetch_deps.FetchError, match="unsafe path"):
        fetch_deps.fetch_starter(tmp_path / "repo", _write(tmp_path / "bad.zip", data))
    assert not (tmp_path / "repo").exists()  # nothing was written, not even the safe file


def _write(path: Path, data: bytes) -> Path:
    path.write_bytes(data)
    return path
