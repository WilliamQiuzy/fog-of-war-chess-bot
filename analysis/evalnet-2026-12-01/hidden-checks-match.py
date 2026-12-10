#!/usr/bin/env python3
"""Checks the other side cannot see, in a local match: what bot A gives and what it faces.

    python hidden-checks-match.py MATCH_DIR [...]

After a move the mover gives check if one of its pieces attacks the other king; the check is
hidden if the other side sees none of the attackers' squares.  It wins at once if the game ends
with the reply (the referee stops a game when a king can be taken).  For A and for B: hidden and
seen checks given per 100 of its moves, the share that wins at once, and so the games per 100
decided that way.  One-off analysis script.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import chess


def read(folder: Path) -> None:
    tally = {bot: defaultdict(float) for bot in "AB"}
    games = 0
    for path in sorted(folder.glob("pair*.json")):
        try:
            game = json.loads(path.read_text())
        except ValueError:
            continue
        a_white = path.stem.endswith("-aw")
        frames = game["frames"]
        games += 1
        for t in range(1, len(frames)):
            mover_white = t % 2 == 1
            bot = "A" if mover_white == a_white else "B"
            tally[bot]["moves"] += 1
            board = chess.Board(None)
            for square, symbol in enumerate(frames[t]["board"]):
                if symbol not in "-?":
                    board.set_piece_at(square, chess.Piece.from_symbol(symbol))
            king = board.king(not mover_white)
            if king is None:
                continue
            attackers = board.attackers(mover_white, king)
            if not attackers:
                continue
            seen = frames[t]["black" if mover_white else "white"]
            kind = "hidden" if all(seen[sq] == "?" for sq in attackers) else "seen"
            wins = t + 2 == len(frames) and "capturable" in game.get("reason", "") and game["result"] == ("1-0" if mover_white else "0-1")
            tally[bot][kind] += 1
            tally[bot][kind + "_win"] += wins
    print(f"{folder.name}: {games} games")
    for bot in "AB":
        s = tally[bot]
        n = max(s["moves"], 1)
        print(f"   {bot} gives: hidden checks {100 * s['hidden'] / n:5.2f} per 100 moves, {s['hidden_win'] / max(s['hidden'], 1):5.1%} win at once "
              f"({100 * s['hidden_win'] / max(games, 1):4.1f} games in 100); seen checks {100 * s['seen'] / n:5.2f}, {s['seen_win'] / max(s['seen'], 1):5.1%} "
              f"({100 * s['seen_win'] / max(games, 1):4.1f} games in 100)")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        read(Path(name).expanduser())
