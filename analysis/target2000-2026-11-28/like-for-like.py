#!/usr/bin/env python3
"""Like for like: our version 10 and its opponents in the same ladder games, by opponent strength.

    PYTHONPATH=~/fow-sprint/repo python like-for-like.py [VERSION=10] [MIN_RATING=1700]

For each group of opponents (by today's rating): our score; who has the first settled lead of 2+
and the score then; and, for each side, what becomes of a fresh lead of 2..4 (never 5+ before):
it grows to 5+, falls back to 1 or less, or the game ends inside the band.  Scores in the
"theirs" columns are THEIR scores.  Settled material: the balance the last time two plies passed
without a capture (pawn 1, minor 3, rook 5, queen 9), read from ply 12 on.  One-off analysis script.
"""
from __future__ import annotations

import glob
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import chess

from sprint.starter_rules import FowBoard

ROOT = Path.home() / "fow-sprint"
VERSION = int(sys.argv[1]) if len(sys.argv) > 1 else 10
FLOOR = float(sys.argv[2]) if len(sys.argv) > 2 else 1700.0
VALUE = ((chess.PAWN, 1), (chess.KNIGHT, 3), (chess.BISHOP, 3), (chess.ROOK, 5), (chess.QUEEN, 9))
GROUPS = ("1700-1799", "1800-1899", "1900-1999", "2000+", "all")


def balance(board: chess.Board) -> int:
    return sum(value * (len(board.pieces(kind, chess.WHITE)) - len(board.pieces(kind, chess.BLACK))) for kind, value in VALUE)


def replay(tallies, white_is_us: bool, ucis: list[str], result: str) -> None:
    truth = FowBoard()
    settled = quiet = 0
    leads = []                                            # our settled lead after every ply from 12
    for ply, uci in enumerate(ucis):
        move = chess.Move.from_uci(uci)
        capture = truth.is_capture(move)
        truth.push(move)
        quiet = 0 if capture else quiet + 1
        if truth.king(True) is None or truth.king(False) is None:
            break
        if quiet >= 2:
            settled = balance(truth)
        if ply >= 12:
            leads.append(settled if white_is_us else -settled)
    points = 0.5 if result == "1/2-1/2" else float((result == "1-0") == white_is_us)
    for t in tallies:
        t["games"]["n"] += 1
        t["games"]["points"] += points
        first = next((x for x in leads if abs(x) >= 2), None)
        who = "nobody" if first is None else "we" if first > 0 else "they"
        t["first " + who]["n"] += 1
        t["first " + who]["points"] += points
        for side, sign in (("we", 1), ("they", -1)):
            own = [sign * x for x in leads]
            start = next((i for i, x in enumerate(own) if 2 <= x <= 4), None)
            if start is None or any(x >= 5 for x in own[:start]):
                continue
            score = points if side == "we" else 1 - points
            path = "ended inside"
            for x in own[start:]:
                if x >= 5:
                    path = "grew"
                    break
                if x <= 1:
                    path = "fell"
                    break
            for key in (side + " piece-up", side + " " + path):
                t[key]["n"] += 1
                t[key]["points"] += score


def main() -> None:
    board0 = json.loads(sorted(ROOT.glob("data/leaderboard-*.json"))[-1].read_text())
    rating = {p["name"]: p.get("rating") or 1500.0 for p in board0["players"]}
    tally = defaultdict(lambda: defaultdict(Counter))
    for path in sorted(glob.glob(str(ROOT / "data/ladder/games/*.json"))):
        g = json.loads(Path(path).read_text())
        white = g["white"] == "Preface"
        other = rating.get(g["black"] if white else g["white"], 0)
        if (g["whiteVersion"] if white else g["blackVersion"]) != VERSION or other < FLOOR:
            continue
        group = "1700-1799" if other < 1800 else "1800-1899" if other < 1900 else "1900-1999" if other < 2000 else "2000+"
        replay((tally[group], tally["all"]), white, [f["move"] for f in g["frames"][1:]], g["result"])
    cell = lambda c: f"{c['n']:4d} {c['points'] / max(c['n'], 1):5.1%}"
    print(f"version {VERSION} against opponents rated {FLOOR:.0f}+; every cell: games, score (the side's own score)")
    print("opponents   games score | first lead of 2+: we / they / nobody (our score) | fresh piece-up 2..4: ours | theirs |"
          " ours: grew / fell / ended inside | theirs: grew / fell / ended inside")
    for key in GROUPS:
        t = tally[key]
        print(f"{key:10s} {cell(t['games'])} | {cell(t['first we'])} / {cell(t['first they'])} / {cell(t['first nobody'])} | {cell(t['we piece-up'])} | {cell(t['they piece-up'])} |"
              f" {cell(t['we grew'])} / {cell(t['we fell'])} / {cell(t['we ended inside'])} | {cell(t['they grew'])} / {cell(t['they fell'])} / {cell(t['they ended inside'])}")


if __name__ == "__main__":
    main()
