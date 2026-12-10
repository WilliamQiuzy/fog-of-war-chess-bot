#!/usr/bin/env python3
"""One version's ladder games from the archive: the first plies, our material balance at plies 16 and 30, the end.

    PYTHONPATH=~/fow-sprint/repo python version_openings.py REPLAYS LEADERBOARD VERSION [PLIES=14] [US_ID]

Moves only, no engine.  A row is marked "DOWN" when we are a piece (3 points) or more behind at ply 16.
Written for the first read of v13 (does the "triangle" set-up still lose a piece early?).  One-off script.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import chess

from sprint.data.replay_store import _shard_paths, iter_shard_records

US = "<team-player-id>"
WORTH = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
POINTS = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def balance(board: chess.Board, colour: chess.Color) -> int:
    """Material of `colour` minus the other side's, in pawns."""
    return sum(WORTH[piece.piece_type] * (1 if piece.color == colour else -1) for piece in board.piece_map().values())


def main() -> None:
    replays, leaderboard, version = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser(), int(sys.argv[3])
    plies = int(sys.argv[4]) if len(sys.argv) > 4 else 14
    us = sys.argv[5] if len(sys.argv) > 5 else US
    table = json.loads(leaderboard.read_text())
    table = table if isinstance(table, list) else table.get("leaderboard") or table.get("players") or table["entries"]
    team = {row.get("playerId", row.get("id")): (row.get("name", row.get("teamName")), row.get("rating") or 0) for row in table}
    rows = []
    for shard in _shard_paths(replays, "compact"):
        for record in iter_shard_records(shard):
            white = record.get("whitePlayerId") == us
            if not white and record.get("blackPlayerId") != us:
                continue
            if record.get("whiteVersion" if white else "blackVersion") != version or record.get("result") not in POINTS:
                continue
            colour = chess.WHITE if white else chess.BLACK
            board, at = chess.Board(), {}
            for ply, uci in enumerate(record["moves"], 1):
                move = chess.Move.from_uci(uci)
                if move not in board.pseudo_legal_moves:  # fog rules: a king may be taken; stop at anything else
                    break
                board.push(move)
                if ply in (16, 30):
                    at[ply] = balance(board, colour)
            points = POINTS[record["result"]] if white else 1 - POINTS[record["result"]]
            name, rating = team.get(record["blackPlayerId" if white else "whitePlayerId"], ("?", 0))
            rows.append((record.get("createdAt", ""), "W" if white else "B", name, round(rating), points,
                         len(record["moves"]), at.get(16), at.get(30), " ".join(record["moves"][:plies])))
    down = {"W": 0, "B": 0}
    for created, side, name, rating, points, length, at16, at30, line in sorted(rows):
        mark = "DOWN" if at16 is not None and at16 <= -3 else "    "
        down[side] += mark == "DOWN"
        print(f"{created[5:16]} {side} {points:3.1f} {name[:16]:16s} {rating:4d} len {length:3d} bal16 {at16!s:>4} bal30 {at30!s:>4} {mark} {line}")
    for side in "WB":
        games = [row for row in rows if row[1] == side]
        print(f"{side}: {len(games)} games, {sum(row[4] for row in games)} points, a piece down at ply 16 in {down[side]}")


if __name__ == "__main__":
    main()
