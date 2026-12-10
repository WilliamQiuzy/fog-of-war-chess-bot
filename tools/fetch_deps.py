"""Fetch the two things this repository uses but does not redistribute, each checked by its SHA-256.

    python tools/fetch_deps.py starter      # starter/  - the course's referee and baseline bots
    python tools/fetch_deps.py stockfish    # third_party/stockfish-16/  - Stockfish 16 sources and its network
    python tools/fetch_deps.py all

``--from-file PATH`` takes a copy you already have instead of downloading (one target at a time; for
``stockfish`` give the source tarball and, with ``--net-file``, the network file).

The starter kit is the course's own material and carries no licence for its Python files, so it is
not committed here.  Stockfish is GPLv3: its sources travel inside a packaged bot (with the licence),
never inside this repository.
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TIMEOUT_SECONDS = 120
USER_AGENT = "fetch_deps (python urllib)"
MAX_BYTES = 128 * 1024 * 1024  # nothing fetched here is near this size


@dataclass(frozen=True)
class Download:
    url: str
    sha256: str
    target: Path  # relative to the repository


STARTER = Download(
    url="https://www.mit.edu/~6.7980/fow/starter/starter.zip",
    sha256="b81f04dc5a84b72d20cb194bcaa694452842d54510827a359377abce98bacb4a",  # snapshot of 2026-10-12
    target=Path("starter"),
)
ENGINE_SOURCE = Download(
    url="https://github.com/official-stockfish/Stockfish/archive/refs/tags/sf_16.tar.gz",
    sha256="a1600ebdaf4e324ba3e10cec2e0c9a810dc64c6f0db5cc955b2fd5e1eefa1cc6",
    target=Path("third_party/stockfish-16/sf_16.tar.gz"),
)
ENGINE_NET = Download(
    url="https://tests.stockfishchess.org/api/nn/nn-5af11540bbfe.nnue",
    sha256="5af11540bbfefcb54e38c5dd000cab4b469dfa7599a1d55be5d2722c20a8929b",
    target=Path("third_party/stockfish-16/nn-5af11540bbfe.nnue"),
)


class FetchError(Exception):
    """A download or a file that is not what it should be."""


def read_source(item: Download, local: Path | None) -> bytes:
    """The bytes of ``item``: from ``local`` when given, else from its URL.  Always checked against its hash."""
    if local is not None:
        try:
            data = local.expanduser().read_bytes()
        except OSError as error:
            raise FetchError(f"cannot read {local}: {error}") from error
        origin = str(local)
    else:
        request = urllib.request.Request(item.url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310 - fixed https URLs
                data = response.read(MAX_BYTES + 1)
        except (OSError, http.client.HTTPException) as error:  # the second: a connection that drops mid-transfer
            raise FetchError(f"cannot download {item.url}: {error!r}") from error
        origin = item.url
    if len(data) > MAX_BYTES:
        raise FetchError(f"{origin} is larger than {MAX_BYTES} bytes")
    found = hashlib.sha256(data).hexdigest()
    if found != item.sha256:
        raise FetchError(f"{origin} has SHA-256 {found}, expected {item.sha256}: not the pinned file")
    return data


def safe_members(archive: zipfile.ZipFile, folder: Path) -> list[zipfile.ZipInfo]:
    """The archive's files, refused as a whole if any would land outside ``folder``, where it is unpacked."""
    members = [info for info in archive.infolist() if not info.is_dir()]
    base = folder.resolve()
    for info in members:
        parts = Path(info.filename).parts
        inside = base in (base / info.filename).resolve().parents
        if Path(info.filename).is_absolute() or ".." in parts or not parts or not inside:
            raise FetchError(f"unsafe path in archive: {info.filename!r}")
    return members


def fetch_starter(repo: Path, local: Path | None) -> list[Path]:
    """Unpack the starter kit into ``repo/starter`` (existing files are overwritten with the pinned ones)."""
    data = read_source(STARTER, local)
    folder = repo / STARTER.target
    written = []
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for info in safe_members(archive, folder):
            path = folder / info.filename
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(archive.read(info))
            written.append(path)
    return written


def fetch_file(repo: Path, item: Download, local: Path | None) -> Path:
    """Store ``item`` under ``repo`` as it is; a copy already there with the right hash is kept."""
    path = repo / item.target
    if local is None and path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == item.sha256:
        return path
    data = read_source(item, local)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("target", choices=("starter", "stockfish", "all"))
    parser.add_argument("--from-file", type=Path, default=None,
                        help="a local copy: starter.zip, or Stockfish's sf_16.tar.gz")
    parser.add_argument("--net-file", type=Path, default=None, help="a local copy of Stockfish's network file")
    parser.add_argument("--repo", type=Path, default=REPO, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.target == "all" and (args.from_file is not None or args.net_file is not None):
        parser.error("--from-file and --net-file go with one target, not with 'all'")
    if args.net_file is not None and args.target != "stockfish":
        parser.error("--net-file goes with the target 'stockfish'")
    try:
        if args.target in ("starter", "all"):
            files = fetch_starter(args.repo, args.from_file if args.target == "starter" else None)
            sys.stdout.write(f"starter: {len(files)} files in {args.repo / STARTER.target}\n")
        if args.target in ("stockfish", "all"):
            source = fetch_file(args.repo, ENGINE_SOURCE, args.from_file if args.target == "stockfish" else None)
            net = fetch_file(args.repo, ENGINE_NET, args.net_file)
            sys.stdout.write(f"stockfish: {source}\nstockfish: {net}\n")
    except FetchError as error:
        sys.stderr.write(f"fetch_deps: {error}\n")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
