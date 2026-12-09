"""Rows of experience on their way from the actors to the learner.

A row is one decision of a learning seat.  Rows of a seat's game are stored in order and end with
a row marked ``done`` that carries the game's result, so a file always holds whole chains.  Actors
write ``<stem>-r<rows>.npz`` files (temporary name first, then renamed); the learner reads the
oldest ones and deletes them.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from sprint.rl.game import Decision
from sprint.rl.moves import pad_moves

INPUT_FIELDS = ("obs", "seen_type", "seen_age", "unseen_age", "lost_now", "own_moves", "captured", "rights", "ply",
                "clock")
INPUT_TYPES = {"ply": np.int32, "clock": np.float32}  # the rest keep the encoder's own types
MOVE_FIELDS = ("mv_index", "mv_promo")
ROW_FIELDS = (*INPUT_FIELDS, "board", "extras", *MOVE_FIELDS, "mv_count", "action", "logp", "reward", "done",
              "kind", "version")
GAME_FIELDS = ("g_kind", "g_score", "g_plies", "g_decided")
SUFFIX = ".npz"


def make_row(decision: Decision, moves: tuple[np.ndarray, np.ndarray], action: int, logp: float, kind: int,
             version: int) -> dict:
    """One decision of a learning seat, before its game's result is known.

    ``moves`` is ``encode_moves`` of the decision's legal moves, ``action`` the index of the one played
    and ``logp`` its log-probability under the policy (of that ``version``) that chose it.
    """
    return {**{name: decision.inputs[name] for name in INPUT_FIELDS}, "board": decision.board,
            "extras": decision.extras, "moves": moves, "action": action, "logp": logp, "kind": kind,
            "version": version}


class RowBuffer:
    """Finished chains waiting to be written."""

    def __init__(self) -> None:
        self._clear()

    def _clear(self) -> None:
        self._rows: list[dict] = []
        self._rewards: list[float] = []
        self._done: list[bool] = []
        self._games: list[tuple[int, float, int, bool]] = []

    def __len__(self) -> int:
        return len(self._rows)

    def add_chain(self, rows: list[dict], reward: float) -> None:
        """A seat's decisions of one finished game, in order, and that seat's result (+1, 0, -1)."""
        if not rows:
            return
        self._rows.extend(rows)
        self._rewards.extend([0.0] * (len(rows) - 1) + [reward])
        self._done.extend([False] * (len(rows) - 1) + [True])

    def add_game(self, kind: int, score: float, plies: int, decided: bool) -> None:
        """A finished game for the statistics: opponent kind, the learning seat's result, length, king taken."""
        self._games.append((kind, score, plies, decided))

    def arrays(self) -> dict[str, np.ndarray]:
        rows = self._rows
        out = {name: np.stack([row[name] for row in rows]).astype(INPUT_TYPES.get(name, rows[0][name].dtype))
               for name in INPUT_FIELDS}
        out["board"] = np.stack([row["board"] for row in rows])
        out["extras"] = np.stack([row["extras"] for row in rows])
        out["mv_index"], out["mv_promo"], out["mv_count"] = pad_moves([row["moves"] for row in rows])
        out["action"] = np.asarray([row["action"] for row in rows], dtype=np.int16)
        out["logp"] = np.asarray([row["logp"] for row in rows], dtype=np.float32)
        out["reward"] = np.asarray(self._rewards, dtype=np.float32)
        out["done"] = np.asarray(self._done, dtype=bool)
        out["kind"] = np.asarray([row["kind"] for row in rows], dtype=np.uint8)
        out["version"] = np.asarray([row["version"] for row in rows], dtype=np.int32)
        games = self._games
        out["g_kind"] = np.asarray([game[0] for game in games], dtype=np.uint8)
        out["g_score"] = np.asarray([game[1] for game in games], dtype=np.float32)
        out["g_plies"] = np.asarray([game[2] for game in games], dtype=np.int32)
        out["g_decided"] = np.asarray([game[3] for game in games], dtype=bool)
        return out

    def flush(self, folder: Path, stem: str) -> Path | None:
        """Write everything to ``folder/<stem>-r<rows>.npz`` and start afresh; None when there is nothing."""
        if not self._rows:
            return None
        arrays = self.arrays()
        path = folder / f"{stem}-r{len(self._rows)}{SUFFIX}"
        temporary = folder / f".{stem}.tmp"
        with temporary.open("wb") as handle:
            np.savez(handle, **arrays)
        os.replace(temporary, path)
        self._clear()
        return path


def rows_in(path: Path) -> int:
    """The row count an actor wrote into a shard's name."""
    return int(path.stem.rsplit("-r", 1)[1])


def pending(folder: Path) -> list[Path]:
    """Finished shards, oldest first.  Safe to call while another process deletes shards."""
    found = []
    for entry in folder.glob(f"*{SUFFIX}"):
        try:
            found.append((entry.stat().st_mtime_ns, entry.name, entry))
        except FileNotFoundError:  # the learner took it between the listing and the look
            continue
    return [path for _, _, path in sorted(found)]


def load_shards(paths: list[Path]) -> dict[str, np.ndarray]:
    """The rows of several shards as one set of arrays, move lists padded to a common width."""
    if not paths:
        raise ValueError("no shards to load")
    loaded = []
    for path in paths:
        with np.load(path) as shard:
            loaded.append({name: shard[name] for name in (*ROW_FIELDS, *GAME_FIELDS)})
    width = max(shard["mv_index"].shape[1] for shard in loaded)
    for shard in loaded:
        extra = width - shard["mv_index"].shape[1]
        if extra:
            for name in MOVE_FIELDS:
                shard[name] = np.pad(shard[name], ((0, 0), (0, extra)))
    return {name: np.concatenate([shard[name] for shard in loaded]) for name in (*ROW_FIELDS, *GAME_FIELDS)}
