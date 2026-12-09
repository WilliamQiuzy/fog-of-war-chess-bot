#!/usr/bin/env python3
"""Turn archived replays into training arrays.

    python -m sprint.data.build_dataset --replays ~/fow-sprint/data/replays \
        --out ~/fow-sprint/data/dataset --workers 8

Each decision in each game becomes one sample: what the mover had been shown
(its last observations plus running memory of where enemy pieces were seen),
and labels that are only known afterwards (the move played, the game result,
the true board, whether the mover was in check).  Boards and observations are
regenerated from the move list with the official referee rules, and every game
is checked against the final board stored in the archive.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chess
import numpy as np

from sprint.data import features as F
from sprint.data.memory import PlayerMemory
from sprint.data.replay_store import _shard_paths, iter_shard_records
from sprint.search import pywrap
from sprint.starter_rules import FowBoard, fow_moves, observation

LOG = logging.getLogger("build_dataset")

REASONS = ("King capturable", "Threefold repetition", "50-move rule", "No legal moves", "Move limit reached")
OTHER_REASON = len(REASONS)
_WHITE_RESULT = {"1-0": F.RESULT_WIN, "0-1": F.RESULT_LOSS, "1/2-1/2": F.RESULT_DRAW}


@dataclass(frozen=True)
class Frame:
    board: str
    white: str
    black: str


def _board_string(board: chess.Board) -> str:
    return "".join(piece.symbol() if (piece := board.piece_at(sq)) else "-" for sq in range(64))


def _walk(moves: list[str]) -> Iterator[tuple[FowBoard, Frame, chess.Move | None]]:
    """Yield (board before the move, frame, move about to be played) for every ply."""
    board = FowBoard()
    for uci in [*moves, None]:
        frame = Frame(_board_string(board), observation(board, chess.WHITE), observation(board, chess.BLACK))
        if uci is None:
            yield board, frame, None
            return
        move = chess.Move.from_uci(uci)
        if move not in fow_moves(board):
            raise ValueError(f"illegal move {uci} at ply {len(board.move_stack)}")
        yield board, frame, move
        board.push(move)


def replay_frames(moves: list[str]) -> Iterator[Frame]:
    """Boards and both observations for every ply, including the final position."""
    for _, frame, _ in _walk(moves):
        yield frame


def leaves_king_capturable(board: FowBoard, move: chess.Move, mover: chess.Color) -> bool:
    """True if ``mover`` loses at once by playing ``move``; ``board`` is left as it was."""
    board.push(move)
    try:
        king = board.king(mover)
        return king is None or board.is_attacked_by(not mover, king)
    finally:
        board.pop()


def game_index_for(replay_id: str) -> int:
    """Stable 31-bit id for a game, so a replay always lands in the same data split."""
    return int.from_bytes(hashlib.sha256(replay_id.encode()).digest()[:4], "big") & 0x7FFFFFFF


def encode_game(record: dict[str, Any], game_index: int, teams: dict[str, int]) -> dict[str, np.ndarray]:
    """Arrays for every decision of one archived game (rows are plies)."""
    moves: list[str] = record["moves"]
    n = len(moves)
    clocks = record["clocks"]
    if len(clocks) != n + 1:
        raise ValueError("clock list does not match the move list")
    time_control = record.get("tc") or [None, None]
    increment = 2.0 if time_control[1] is None else float(time_control[1])
    white_result = _WHITE_RESULT.get(record["result"])
    if white_result is None:
        raise ValueError(f"unfinished game: {record['result']!r}")
    ids = {chess.WHITE: record.get("whitePlayerId"), chess.BLACK: record.get("blackPlayerId")}
    versions = {chess.WHITE: record.get("whiteVersion") or 0, chess.BLACK: record.get("blackVersion") or 0}

    out: dict[str, np.ndarray] = {
        "obs": np.full((n, F.HISTORY, 64), F.OBS_PAD, dtype=np.uint8),
        "seen_type": np.zeros((n, 64), dtype=np.uint8),
        "seen_age": np.zeros((n, 64), dtype=np.uint8),
        "unseen_age": np.zeros((n, 64), dtype=np.uint8),
        "lost_now": np.zeros((n, 64), dtype=bool),
        "own_moves": np.full((n, 8), F.NO_SQUARE, dtype=np.uint8),
        "rights": np.zeros(n, dtype=np.uint8),
        "captured": np.zeros((n, len(F.CAPTURABLE_TYPES)), dtype=np.uint8),
        "clock": np.zeros(n, dtype=np.float32),
        "used": np.zeros(n, dtype=np.float32),
        "ply": np.arange(n, dtype=np.uint16),
        "color": np.zeros(n, dtype=np.uint8),
        "game": np.full(n, game_index, dtype=np.int32),
        "team": np.zeros(n, dtype=np.int16),
        "opp": np.zeros(n, dtype=np.int16),
        "version": np.zeros(n, dtype=np.int16),
        "opp_version": np.zeros(n, dtype=np.int16),
        "move_from": np.zeros(n, dtype=np.uint8),
        "move_to": np.zeros(n, dtype=np.uint8),
        "promo": np.zeros(n, dtype=np.uint8),
        "result": np.zeros(n, dtype=np.uint8),
        "board": np.zeros((n, 64), dtype=np.uint8),
        "in_check": np.zeros(n, dtype=bool),
        "move_loses": np.zeros(n, dtype=bool),
        "danger": np.zeros((n, 64), dtype=bool),
    }
    legal_flat: list[int] = []
    legal_loses: list[bool] = []  # per entry of legal_flat: the move leaves the mover's king capturable
    legal_hang: list[int] = []    # per entry: centipawns / HANG_STEP the reply to the move can win by captures
    try:
        reply_gains = pywrap.game_move_losses(moves)
    except pywrap.SearchError as error:
        raise ValueError(str(error)) from error
    legal_ptr = np.zeros(n + 1, dtype=np.uint32)
    memory = {chess.WHITE: PlayerMemory(), chess.BLACK: PlayerMemory()}
    final_board = ""

    for ply, (board, frame, move) in enumerate(_walk(moves)):
        final_board = frame.board
        for side, text in ((chess.WHITE, frame.white), (chess.BLACK, frame.black)):
            memory[side].observe(F.encode_observation(text, side))
        if move is None:
            break
        mover = board.turn
        mine = memory[mover]
        side_index = 0 if mover == chess.WHITE else 1

        for name, values in mine.snapshot().items():
            out[name][ply] = values
        out["rights"][ply] = int(board.has_kingside_castling_rights(mover)) | (
            int(board.has_queenside_castling_rights(mover)) << 1
        )
        out["clock"][ply] = clocks[ply][side_index]
        out["used"][ply] = clocks[ply][side_index] + increment - clocks[ply + 1][side_index]
        out["color"][ply] = int(mover)
        out["team"][ply] = teams.get(ids[mover], -1)
        out["opp"][ply] = teams.get(ids[not mover], -1)
        out["version"][ply] = versions[mover]
        out["opp_version"][ply] = versions[not mover]
        out["move_from"][ply] = F.canonical_square(move.from_square, mover)
        out["move_to"][ply] = F.canonical_square(move.to_square, mover)
        out["promo"][ply] = F.PROMO_CODES[move.promotion]
        mover_result = white_result if mover == chess.WHITE else 2 - white_result
        out["result"][ply] = mover_result
        out["board"][ply] = F.encode_board(frame.board, mover)
        king = board.king(mover)
        out["in_check"][ply] = king is not None and board.is_attacked_by(not mover, king)
        attacked = 0
        for square in chess.scan_forward(board.occupied_co[not mover]):
            attacked |= board.attacks_mask(square)
        squares = np.fromiter(chess.scan_forward(attacked), dtype=np.int64)
        out["danger"][ply, squares if mover == chess.WHITE else squares ^ 56] = True
        probe = board.copy(stack=False)
        loses: dict[int, bool] = {}
        hangs: dict[int, int] = {}
        gains = reply_gains[ply]
        for candidate in fow_moves(board):  # promotions to one square share an index and a label
            index = F.policy_index(candidate.from_square, candidate.to_square, mover)
            if index not in loses:
                loses[index] = leaves_king_capturable(probe, candidate, mover)
            if index not in hangs or candidate.promotion == chess.QUEEN:  # of the promotions, the queen's
                hangs[index] = gains[(candidate.from_square, candidate.to_square, candidate.promotion or 0)]
        legal = sorted(loses)
        legal_flat.extend(legal)
        legal_loses.extend(loses[index] for index in legal)
        legal_hang.extend(min(255, round(hangs[index] / F.HANG_STEP)) for index in legal)
        legal_ptr[ply + 1] = len(legal_flat)

        # Bookkeeping for the mover's later samples; `board` is pushed after this body.
        victim = None
        if board.is_capture(move):
            victim = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
        mine.record_own_move(int(out["move_from"][ply]), int(out["move_to"][ply]), victim)
        after = board.copy(stack=False)
        after.push(move)
        own_king = after.king(mover)
        out["move_loses"][ply] = own_king is None or after.is_attacked_by(not mover, own_king)

    if final_board != record.get("finalBoard"):
        raise ValueError("regenerated final board differs from the archived one")
    out["legal_flat"] = np.asarray(legal_flat, dtype=np.uint16)
    out["legal_loses"] = np.asarray(legal_loses, dtype=bool)
    out["legal_hang"] = np.asarray(legal_hang, dtype=np.uint8)
    out["legal_ptr"] = legal_ptr
    return out


def _concatenate(games: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    keys = [key for key in games[0] if key != "legal_ptr"]
    merged = {key: np.concatenate([game[key] for game in games]) for key in keys}
    pointers = [np.zeros(1, dtype=np.uint64)]
    offset = 0
    for game in games:
        pointers.append(game["legal_ptr"][1:].astype(np.uint64) + offset)
        offset += int(game["legal_ptr"][-1])
    merged["legal_ptr"] = np.concatenate(pointers)
    return merged


def build_shard(source: Path, target: Path, teams: dict[str, int], skip_ids: frozenset[str]) -> dict[str, Any]:
    """Encode one replay shard into one ``.npz``; return counts for the log.

    ``skip_ids`` are games that an earlier shard already provides.
    """
    games: list[dict[str, np.ndarray]] = []
    seen: set[str] = set(skip_ids)
    table: dict[str, list[Any]] = {name: [] for name in (
        "g_id", "g_created", "g_white", "g_black", "g_wver", "g_bver", "g_result", "g_reason", "g_plies")}
    errors: list[dict[str, str]] = []
    for record in iter_shard_records(source):
        if not record.get("moves"):
            errors.append({"id": record.get("id", "?"), "error": "no moves"})
            continue
        if record["id"] in seen:
            continue
        seen.add(record["id"])
        try:
            games.append(encode_game(record, game_index_for(record["id"]), teams))
        except (ValueError, KeyError, IndexError) as error:
            errors.append({"id": record.get("id", "?"), "error": f"{type(error).__name__}: {error}"})
            continue
        reason = record.get("reason")
        table["g_id"].append(record["id"])
        table["g_created"].append(record.get("createdAt") or "")
        table["g_white"].append(teams.get(record.get("whitePlayerId"), -1))
        table["g_black"].append(teams.get(record.get("blackPlayerId"), -1))
        table["g_wver"].append(record.get("whiteVersion") or 0)
        table["g_bver"].append(record.get("blackVersion") or 0)
        table["g_result"].append(_WHITE_RESULT[record["result"]])
        table["g_reason"].append(REASONS.index(reason) if reason in REASONS else OTHER_REASON)
        table["g_plies"].append(len(record["moves"]))
    summary = {"shard": source.name, "games": len(games), "errors": len(errors), "samples": 0}
    if games:
        arrays = _concatenate(games)
        arrays.update({name: np.asarray(values) for name, values in table.items()})
        arrays["feature_version"] = np.asarray(F.FEATURE_VERSION)
        summary["samples"] = int(len(arrays["ply"]))
        temp = target.with_name("tmp-" + target.name)  # must not match the ds-*.npz pattern
        np.savez_compressed(temp, **arrays)
        os.replace(temp, target)
    if errors:
        target.with_suffix(".errors.json").write_text(json.dumps(errors, indent=1) + "\n")
    return summary


def load_teams(replays: Path) -> dict[str, int]:
    """Stable small integer per player id, from every id in the game index."""
    ids: set[str] = set()
    with (replays / "index.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            if not line.endswith("\n"):
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            ids.update(pid for pid in (entry.get("whitePlayerId"), entry.get("blackPlayerId")) if pid)
    return {pid: number for number, pid in enumerate(sorted(ids))}


def _job(args: tuple[str, str, dict[str, int], frozenset[str]]) -> dict[str, Any]:
    source, target, teams, skip_ids = args
    return build_shard(Path(source), Path(target), teams, skip_ids)


def _is_current(target: Path) -> bool:
    """True if ``target`` exists and was written by this version of the encoder."""
    if not target.exists():
        return False
    try:
        with np.load(target) as shard:
            return "feature_version" in shard.files and int(shard["feature_version"]) == F.FEATURE_VERSION
    except (OSError, ValueError):
        return False


def build_all(
    replays: Path,
    out: Path,
    workers: int,
    include_open: bool = False,
    limit: int | None = None,
) -> dict[str, int]:
    """Encode every replay shard that has no up-to-date output yet; return totals.

    The newest replay shard may still be open in the fetcher, so it is skipped
    unless ``include_open`` is set.  A game that appears in more than one shard
    is encoded only for the first of them.
    """
    out.mkdir(parents=True, exist_ok=True)
    teams_path = out / "teams.json"
    teams: dict[str, int] = json.loads(teams_path.read_text()) if teams_path.exists() else {}
    for pid in sorted(set(load_teams(replays)) - set(teams)):
        teams[pid] = len(teams)  # ids only ever get appended, so old shards stay valid
    teams_path.write_text(json.dumps(teams, indent=1) + "\n")

    shards = _shard_paths(replays, "compact")
    if not include_open:
        shards = shards[:-1]
    jobs = []
    earlier: set[str] = set()
    for source in shards:
        number = int(source.name.split("-")[1].split(".")[0])
        target = out / f"ds-{number:05d}.npz"
        ids = {record["id"] for record in iter_shard_records(source) if "id" in record}
        if not _is_current(target):
            jobs.append((str(source), str(target), teams, frozenset(ids & earlier)))
        earlier |= ids
    jobs = jobs[:limit] if limit is not None else jobs
    LOG.info("%d shards to encode with %d workers (%d teams)", len(jobs), workers, len(teams))
    totals = {"games": 0, "samples": 0, "errors": 0}
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        for summary in pool.map(_job, jobs):
            for key in totals:
                totals[key] += summary[key]
            LOG.info("encoded %s", json.dumps(summary))
    LOG.info("done %s", json.dumps(totals))
    return totals


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replays", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--include-open", action="store_true",
                        help="also encode the newest shard (only when the fetcher is not running)")
    parser.add_argument("--limit", type=int, default=None, help="encode at most this many shards")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_all(args.replays.expanduser(), args.out.expanduser(), args.workers, args.include_open, args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
