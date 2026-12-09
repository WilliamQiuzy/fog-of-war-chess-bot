"""Blunder and check statistics from a replay: the leading indicators of strength here.

In this game most results come from one of two mistakes: being in check and not
getting out, or moving into an attack.  Counting them per move needs far fewer
games than a win rate does, and real arena teams can be measured the same way.
"""
from __future__ import annotations

from dataclasses import dataclass, fields
from typing import Any

import chess

from sprint.starter_rules import FowBoard


@dataclass(frozen=True)
class SideStats:
    """Counts for one player over one or more games."""

    moves: int = 0
    in_check_visible: int = 0  # decisions made while in check with a checking piece in view
    in_check_hidden: int = 0  # ... with no checking piece in view
    failed_visible: int = 0  # of those, the move left the king capturable (game lost)
    failed_hidden: int = 0
    walked_in: int = 0  # not in check, yet the move left the king capturable

    def __add__(self, other: SideStats) -> SideStats:
        return SideStats(*(getattr(self, f.name) + getattr(other, f.name) for f in fields(self)))

    def rates(self) -> dict[str, float | int]:
        def ratio(part: int, whole: int) -> float:
            return round(part / whole, 4) if whole else float("nan")

        return {
            "moves": self.moves,
            "walked_in_per_1000_moves": round(1000 * self.walked_in / self.moves, 2) if self.moves else float("nan"),
            "in_check_hidden": self.in_check_hidden,
            "failed_hidden_rate": ratio(self.failed_hidden, self.in_check_hidden),
            "in_check_visible": self.in_check_visible,
            "failed_visible_rate": ratio(self.failed_visible, self.in_check_visible),
        }


def replay_stats(replay: dict[str, Any]) -> dict[str, SideStats]:
    """``{"white": SideStats, "black": SideStats}`` for one replay (arena or local referee format)."""
    counts = {side: dict.fromkeys((f.name for f in fields(SideStats)), 0) for side in (True, False)}
    board = FowBoard()
    frames = replay["frames"]
    for ply in range(len(frames) - 1):
        mover = board.turn
        mine = counts[mover]
        view = frames[ply]["white" if mover else "black"]
        king = board.king(mover)
        checkers = list(board.attackers(not mover, king)) if king is not None else []
        move = chess.Move.from_uci(frames[ply + 1]["move"])
        board.push(move)
        own_king = board.king(mover)
        lost = own_king is None or board.is_attacked_by(not mover, own_king)
        mine["moves"] += 1
        if not checkers:
            mine["walked_in"] += lost
        elif any(view[square] != "?" for square in checkers):
            mine["in_check_visible"] += 1
            mine["failed_visible"] += lost
        else:
            mine["in_check_hidden"] += 1
            mine["failed_hidden"] += lost
    return {"white": SideStats(**counts[True]), "black": SideStats(**counts[False])}
