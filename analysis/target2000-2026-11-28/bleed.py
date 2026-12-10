#!/usr/bin/env python3
"""How our pieces are lost in our own ladder games, by how the game stood: was the piece guarded, did we walk it there, did we see the taker.

    python bleed.py [VERSION=10]

Every capture of one of our knights, bishops, rooks or queens by the opponent, in the games of that
version.  "ahead" / "level" / "behind": our material lead before our own move that came before the
capture (3+, within 2, -3 or worse), so that an exchange under way does not count as a lead.  For each band: such captures per 100 of our moves in that band, and of them the share
where we had just moved the piece there, where the taker stood on a square we did not see when we
chose our move, where another piece of ours guarded the square, where we took back at once, and
the mean material the event cost (the piece, less what our own move had just taken on that
square, less what we took back).  One-off analysis script.
"""
from __future__ import annotations

import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
VERSION = int(sys.argv[1]) if len(sys.argv) > 1 else 10


def lead(board: str, white: bool) -> int:
    return sum(VALUE[c.lower()] * (1 if c.isupper() == white else -1) for c in board if c.lower() in VALUE)


def as_board(text: str, white_to_move: bool) -> chess.Board:
    board = chess.Board(None)
    for square, symbol in enumerate(text):
        if symbol not in "-?":
            board.set_piece_at(square, chess.Piece.from_symbol(symbol))
    board.turn = white_to_move
    return board


def band_of(balance: int) -> str:
    return "ahead 3+" if balance >= 3 else "behind 3+" if balance <= -3 else "level"


def main() -> None:
    moves = defaultdict(int)
    events = defaultdict(list)  # band -> (walked, unseen, guarded, retaken, cost)
    for path in glob.glob(str(ROOT / "data/ladder/games/*.json")):
        game = json.loads(Path(path).read_text())
        white = game["white"] == "Preface"
        if (game["whiteVersion"] if white else game["blackVersion"]) != VERSION:
            continue
        frames, view = game["frames"], "white" if white else "black"
        for t in range(1, len(frames)):
            ours = (t % 2 == 1) == white  # the move that led to frame t was ours
            before = frames[t - 1]["board"]
            if ours:
                moves[band_of(lead(before, white))] += 1
                continue
            target = chess.parse_square(frames[t]["move"][2:4])
            victim = before[target]
            if victim in "-?" or victim.isupper() != white or VALUE[victim.lower()] < 3:
                continue
            earlier = frames[t - 2]["board"] if t >= 2 else before   # before our own move
            balance = lead(earlier, white)
            mine = frames[t - 1]["move"] if t >= 2 else None       # our move just before the capture
            walked = mine is not None and chess.parse_square(mine[2:4]) == target
            took = VALUE[earlier[target].lower()] if walked and earlier[target] not in "-?" else 0
            origin = chess.parse_square(frames[t]["move"][0:2])
            knew = frames[t - 2][view] if t >= 2 else frames[0][view]   # what we saw when we chose that move
            unseen = knew[origin] == "?" or knew[origin] == "-"          # the taker was not there to be seen
            position = as_board(before, not white)
            guards = [s for s in position.attackers(white, target)]
            guarded = bool(guards)
            retaken = t + 1 < len(frames) and chess.parse_square(frames[t + 1]["move"][2:4]) == target
            taker = before[origin]
            cost = VALUE[victim.lower()] - took - (VALUE[taker.lower()] if retaken and taker not in "-?" else 0)
            events[band_of(balance)].append((walked, unseen, guarded, retaken, cost))
    print(f"version {VERSION}: our pieces (knight or better) taken by the opponent")
    print("band        our moves  taken  per 100 moves   we had just moved it there   taker unseen   square guarded   taken back   mean cost")
    for band in ("ahead 3+", "level", "behind 3+"):
        rows = events[band]
        if not rows:
            continue
        n = len(rows)
        share = lambda i: sum(r[i] for r in rows) / n
        print(f"{band:10s}  {moves[band]:8d}  {n:5d}  {100 * n / moves[band]:8.2f}        {share(0):8.0%}                 {share(1):6.0%}        {share(2):6.0%}          {share(3):6.0%}      {sum(r[4] for r in rows) / n:5.2f}")
        loose = [r for r in rows if not r[2]]
        tight = [r for r in rows if r[2]]
        print(f"            of them on an unguarded square: {len(loose)} ({len(loose) / n:.0%}), mean cost {sum(r[4] for r in loose) / max(len(loose), 1):.2f}; "
              f"on a guarded one: {len(tight)}, taken back {sum(r[3] for r in tight) / max(len(tight), 1):.0%}, mean cost {sum(r[4] for r in tight) / max(len(tight), 1):.2f}")
        print(f"            material lost this way per 100 of our moves: unguarded {100 * sum(r[4] for r in loose) / moves[band]:.1f}, guarded {100 * sum(r[4] for r in tight) / moves[band]:.1f}")


if __name__ == "__main__":
    main()
