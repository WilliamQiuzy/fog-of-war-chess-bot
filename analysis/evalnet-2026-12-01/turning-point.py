#!/usr/bin/env python3
"""Where a led game turns: in the games bot A led by a piece and lost, the captures that took the lead away.

    python turning-point.py MATCH_DIR [...]

For each such game, every capture of an A piece (knight or better) from the first lead until A is
no longer ahead (balance below +1): which piece, whether A had just moved it there quietly, taken
there, or it was taken where it stood, whether A saw the taker's square when it chose its move,
and whether one of A's men guarded the square.  Then the tallies.  One-off analysis script.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import chess

VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
NAME = {"n": "knight", "b": "bishop", "r": "rook", "q": "queen"}


def as_board(text: str) -> chess.Board:
    board = chess.Board(None)
    for square, symbol in enumerate(text):
        if symbol not in "-?":
            board.set_piece_at(square, chess.Piece.from_symbol(symbol))
    return board


def read(folder: Path) -> None:
    pieces, kinds, seen, guarded, games, events = Counter(), Counter(), Counter(), Counter(), 0, 0
    first_piece = Counter()
    for path in sorted(folder.glob("pair*.json")):
        try:
            game = json.loads(path.read_text())
        except ValueError:
            continue
        white = path.stem.endswith("-aw")
        if game["result"] == "1/2-1/2" or (game["result"] == "1-0") == white:
            continue  # A did not lose
        frames, view, sign = game["frames"], "white" if white else "black", 1 if white else -1
        leads = [sign * sum(VALUE[c.lower()] * (1 if c.isupper() else -1) for c in f["board"] if c.lower() in VALUE) for f in frames]
        at = next((ply for ply in range(len(leads) - 2) if abs(leads[ply]) >= 3 and leads[ply] * leads[ply + 2] > 0 and abs(leads[ply + 2]) >= 3), None)
        if at is None or leads[at] < 0:
            continue
        games += 1
        first = True
        for t in range(max(at, 2), len(frames)):
            if (t % 2 == 1) == white:
                continue  # A's own move
            if leads[t - 2] < 1:
                break  # the lead is gone
            before = frames[t - 1]["board"]
            target = chess.parse_square(frames[t]["move"][2:4])
            victim = before[target]
            if victim in "-?" or victim.isupper() != white or VALUE[victim.lower()] < 3:
                continue
            earlier = frames[t - 2]["board"]
            walked = chess.parse_square(frames[t - 1]["move"][2:4]) == target
            took = walked and earlier[target] not in "-?"
            origin = chess.parse_square(frames[t]["move"][0:2])
            events += 1
            pieces[NAME[victim.lower()]] += 1
            kinds["took there, taken back" if took else "moved there quietly, taken" if walked else "taken where it stood"] += 1
            seen["taker's square unseen" if frames[t - 2][view][origin] in "?-" else "taker seen"] += 1
            guarded["guarded" if as_board(before).attackers(white, target) else "unguarded"] += 1
            if first:
                first_piece[f"{NAME[victim.lower()]}, {'quiet move' if walked and not took else 'capture' if took else 'stood'}"] += 1
                first = False
    print(f"{folder.name}: {games} games led and lost, {events} pieces taken while still ahead ({events / max(games, 1):.1f} a game)")
    for title, tally in (("piece", pieces), ("how", kinds), ("sight", seen), ("square", guarded)):
        print(f"   {title:6s} " + ", ".join(f"{k} {v} ({v / max(events, 1):.0%})" for k, v in tally.most_common()))
    print("   the first of them in a game: " + ", ".join(f"{k} {v}" for k, v in first_piece.most_common(8)))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        read(Path(name).expanduser())
