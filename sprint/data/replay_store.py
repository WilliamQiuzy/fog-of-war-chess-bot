"""On-disk format for archived arena replays.

A raw arena replay repeats the full board and both observations on every ply
(~27 KB per game).  All of that is a deterministic function of the move list
under the published rules, so the archive keeps a *compact* record per game
(moves, clocks, metadata, final board as a checksum) and only a small
deterministic sample of raw replays for cross-checking the rules engine.

Records are stored as gzip-compressed JSON lines in rotating shard files.  A
writer never appends to an existing shard, so a crash can damage at most the
tail of the shard that was open at the time.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import logging
import re
import zlib
from collections.abc import Iterator
from pathlib import Path
from types import TracebackType
from typing import Any

LOG = logging.getLogger(__name__)

BOARD_CHARS = frozenset("-PNBRQKpnbrqk")
RAW_SAMPLE_MODULUS = 100
_SHARD_RE = re.compile(r"^(?P<prefix>[a-z]+)-(?P<index>\d{5})\.jsonl\.gz$")
_COPIED_FIELDS = (
    "id",
    "createdAt",
    "rulesVersion",
    "white",
    "black",
    "whitePlayerId",
    "blackPlayerId",
    "whiteVersion",
    "blackVersion",
    "whiteStaff",
    "blackStaff",
    "whiteExternal",
    "blackExternal",
    "result",
    "reason",
)
_REQUIRED_FIELDS = ("id", "white", "black", "result", "reason", "frames")


class ReplayFormatError(ValueError):
    """The replay does not have the structure the archive relies on."""


def _check_board(board: Any, ply: int) -> str:
    if not isinstance(board, str) or len(board) != 64 or not set(board) <= BOARD_CHARS:
        raise ReplayFormatError(f"frame {ply}: malformed board")
    return board


def compact_record(raw: dict[str, Any]) -> dict[str, Any]:
    """Return the compact archive record for one raw replay (input untouched)."""
    missing = [name for name in _REQUIRED_FIELDS if name not in raw]
    if missing:
        raise ReplayFormatError(f"missing fields: {missing}")
    frames = raw["frames"]
    if not isinstance(frames, list) or not frames:
        raise ReplayFormatError("replay has no frames")
    try:
        return _compact(raw, frames)
    except (TypeError, AttributeError, KeyError, ValueError) as error:
        if isinstance(error, ReplayFormatError):
            raise
        raise ReplayFormatError(f"unexpected replay structure: {type(error).__name__}: {error}") from error


def _compact(raw: dict[str, Any], frames: list[Any]) -> dict[str, Any]:
    moves: list[str] = []
    clocks: list[list[float]] = []
    for index, frame in enumerate(frames):
        if frame.get("ply") != index:
            raise ReplayFormatError(f"frame {index}: ply is {frame.get('ply')!r}")
        _check_board(frame.get("board"), index)
        move = frame.get("move")
        if index == 0:
            if move is not None:
                raise ReplayFormatError("frame 0 must not carry a move")
        elif not isinstance(move, str) or not re.fullmatch(r"[a-h][1-8][a-h][1-8][qrbn]?", move):
            raise ReplayFormatError(f"frame {index}: bad move {move!r}")
        else:
            moves.append(move)
        frame_clocks = frame.get("clocks")
        if not isinstance(frame_clocks, list) or len(frame_clocks) != 2:
            raise ReplayFormatError(f"frame {index}: bad clocks")
        clocks.append([float(frame_clocks[0]), float(frame_clocks[1])])

    time_control = raw.get("timeControl") or {}
    record: dict[str, Any] = {name: raw.get(name) for name in _COPIED_FIELDS}
    record.update(
        tc=[time_control.get("baseSeconds"), time_control.get("incrementSeconds")],
        plies=len(moves),
        moves=moves,
        clocks=clocks,
        finalBoard=frames[-1]["board"],
    )
    return record


def is_raw_sample(game_id: str) -> bool:
    """Deterministically pick ~1% of games whose raw replay is kept in full."""
    digest = hashlib.sha256(game_id.encode()).digest()
    return int.from_bytes(digest[:8], "big") % RAW_SAMPLE_MODULUS == 0


def _shard_paths(directory: Path, prefix: str) -> list[Path]:
    found = []
    for path in directory.iterdir() if directory.is_dir() else ():
        match = _SHARD_RE.match(path.name)
        if match and match["prefix"] == prefix:
            found.append((int(match["index"]), path))
    return [path for _, path in sorted(found)]


def iter_shard_records(path: Path) -> Iterator[dict[str, Any]]:
    """Yield the intact records of one shard, stopping quietly at a damaged tail."""
    try:
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            for line in handle:
                if not line.endswith("\n"):
                    return  # partial last line of an interrupted write
                yield json.loads(line)
    except (EOFError, zlib.error, gzip.BadGzipFile, json.JSONDecodeError, OSError) as error:
        LOG.warning("shard %s is damaged after its readable prefix: %s", path.name, error)


def scan_done_ids(directory: Path, prefix: str) -> set[str]:
    """Ids of every game that can be read back from the shards on disk."""
    return {
        record["id"]
        for path in _shard_paths(directory, prefix)
        for record in iter_shard_records(path)
        if "id" in record
    }


class ShardWriter:
    """Append records to rotating ``<prefix>-NNNNN.jsonl.gz`` files."""

    def __init__(self, directory: Path, prefix: str, shard_size: int = 2000) -> None:
        if shard_size <= 0:
            raise ValueError("shard_size must be positive")
        self._directory = directory
        self._prefix = prefix
        self._shard_size = shard_size
        self._handle: gzip.GzipFile | None = None
        self._in_shard = 0
        self._closed = False
        directory.mkdir(parents=True, exist_ok=True)
        existing = _shard_paths(directory, prefix)
        last = _SHARD_RE.match(existing[-1].name) if existing else None
        self._next_index = int(last["index"]) + 1 if last else 0

    def __enter__(self) -> ShardWriter:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def write(self, record: dict[str, Any]) -> None:
        if self._closed:
            raise ValueError("write to a closed ShardWriter")
        if self._handle is None:
            path = self._directory / f"{self._prefix}-{self._next_index:05d}.jsonl.gz"
            self._next_index += 1
            self._handle = gzip.open(path, "xb")  # never reuse an existing shard
            self._in_shard = 0
        line = json.dumps(record, separators=(",", ":")) + "\n"  # ASCII-only: any team name is safe
        self._handle.write(line.encode("ascii"))
        self._in_shard += 1
        if self._in_shard >= self._shard_size:
            self._finish_shard()

    def flush(self) -> None:
        """Make everything written so far readable even if the process dies."""
        if self._handle is not None:
            self._handle.flush(zlib.Z_FULL_FLUSH)
            self._handle.fileobj.flush()  # type: ignore[union-attr]

    def _finish_shard(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def close(self) -> None:
        """Finish the open shard; the writer cannot be used afterwards."""
        self._finish_shard()
        self._closed = True
