#!/usr/bin/env python3
"""Do we take the pieces that look free?  Team by team, and our opponents in the same games.

    PYTHONPATH=~/fow-sprint/repo python free-captures.py [SINCE=2026-11-15] [MIN_RATING=1700]

Archive games between teams rated MIN_RATING or more, replayed under the referee's rules, plus our
version-10 ladder games (opponents rated MIN_RATING or more; "(opponent)" is the other side of
those same games).  At every own move from ply 12 on, not in check: the most valuable enemy
knight, bishop, rook or queen that the mover sees, can capture, and sees no defender of (what it
does not see may hide one) is a piece that "looks free".  Booked by the cheapest of the mover's
pieces that can take it:

  safe     the taker is worth no more than the piece (nothing to lose even if it is defended)
  risky    the taker is worth more (queen takes rook or minor, rook takes minor)

For each: how often such a chance comes up per 100 own moves, how often the piece is taken at
that move (by any piece), how often it truly is free (no enemy attacker of the square on the true
board), and, when it is taken by the risky taker, how often the taker is taken back at once.
One-off analysis script.
"""
from __future__ import annotations

import glob
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import chess

from sprint.starter_rules import FowBoard, fow_moves, observation

ROOT = Path.home() / "fow-sprint"
SINCE = sys.argv[1] if len(sys.argv) > 1 else "2026-11-15"
FLOOR = float(sys.argv[2]) if len(sys.argv) > 2 else 1700.0
FIRST = 12
OURS = "Preface v10 (ladder)"
VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100}
TEAMS = 16


def as_seen(view: str) -> chess.Board:
    """The board the mover sees: unknown squares empty."""
    board = chess.Board(None)
    for square, symbol in enumerate(view):
        if symbol not in "-?":
            board.set_piece_at(square, chess.Piece.from_symbol(symbol))
    return board


def games(rating: dict[str, float]):
    for path in sorted(glob.glob(str(ROOT / "data/replays/compact-*.jsonl.gz"))):
        with gzip.open(path, "rt") as source:
            for line in source:
                g = json.loads(line)
                if g["createdAt"][:10] >= SINCE and rating.get(g["white"], 0) >= FLOOR and rating.get(g["black"], 0) >= FLOOR:
                    yield g["white"], g["black"], g["moves"]
    for path in sorted(glob.glob(str(ROOT / "data/ladder/games/*.json"))):
        g = json.loads(Path(path).read_text())
        white = g["white"] == "Preface"
        if (g["whiteVersion"] if white else g["blackVersion"]) != 10 or rating.get(g["black"] if white else g["white"], 0) < FLOOR:
            continue
        yield (OURS if white else "(opponent)"), ("(opponent)" if white else OURS), [f["move"] for f in g["frames"][1:]]


def replay(white: str, black: str, ucis: list[str], tally) -> None:
    moves = [chess.Move.from_uci(u) for u in ucis]
    truth = FowBoard()
    for ply, move in enumerate(moves):
        mover = truth.turn
        if ply >= FIRST and truth.king(mover) is not None and not truth.attackers(not mover, truth.king(mover)):
            s = tally[white if mover else black]
            s["moves"] += 1
            view = observation(truth, mover)
            seen = as_seen(view)
            takers = defaultdict(list)                    # target square -> values of my pieces that can take there
            for option in fow_moves(truth):
                victim = truth.piece_at(option.to_square)
                if victim is not None and victim.color != mover and victim.piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
                    takers[option.to_square].append(VALUE[truth.piece_type_at(option.from_square)])
            best = None
            for square, values in takers.items():
                if seen.attackers(not mover, square):
                    continue                              # a defender in plain sight
                worth = VALUE[truth.piece_type_at(square)]
                if best is None or worth > best[1]:
                    best = (square, worth, min(values))
            if best is not None:
                square, worth, cheapest = best
                kind = "safe" if cheapest <= worth else "risky"
                taken = move.to_square == square
                free = not truth.attackers(not mover, square)
                s[kind] += 1
                s[kind + " taken"] += taken
                s[kind + " free"] += free
                s[kind + " free taken"] += free and taken
                s[kind + " guarded taken"] += (not free) and taken
                s[kind + " guarded"] += not free
                if taken and kind == "risky":
                    back = ply + 1 < len(moves) and moves[ply + 1].to_square == square
                    s["risky taken back"] += back
        truth.push(move)
        if truth.king(True) is None or truth.king(False) is None:
            break


def main() -> None:
    board0 = json.loads(sorted(ROOT.glob("data/leaderboard-*.json"))[-1].read_text())
    rating = {p["name"]: p.get("rating") or 1500.0 for p in board0["players"]}
    tally = defaultdict(lambda: defaultdict(float))
    count = 0
    for white, black, moves in games(rating):
        replay(white, black, moves, tally)
        count += 1
    rating[OURS] = 3000.0
    teams = sorted((t for t in tally if not t.startswith("(") and tally[t]["moves"] >= 15000), key=lambda t: -rating.get(t, 0))[:TEAMS]
    teams.insert(1, "(opponent)")
    print(f"{count} games since {SINCE} between {FLOOR:.0f}+ teams; own moves from ply {FIRST}, not in check")
    print("a piece that looks free (seen, capturable, no defender in sight), by the cheapest taker")
    print("team                 | safe taker: per 100 moves  taken  truly free | risky taker: per 100 moves  taken  truly free  taken when free / when guarded  taker taken back")
    for team in teams:
        s = tally[team]
        n = max(s["moves"], 1)
        print(f"{team[:20]:20s} |     {100 * s['safe'] / n:5.2f}         {s['safe taken'] / max(s['safe'], 1):5.1%}   {s['safe free'] / max(s['safe'], 1):5.1%}    |"
              f"      {100 * s['risky'] / n:5.2f}          {s['risky taken'] / max(s['risky'], 1):5.1%}   {s['risky free'] / max(s['risky'], 1):5.1%}"
              f"       {s['risky free taken'] / max(s['risky free'], 1):5.1%} / {s['risky guarded taken'] / max(s['risky guarded'], 1):5.1%}"
              f"            {s['risky taken back'] / max(s['risky taken'], 1):5.1%}   [{int(s['safe'])} / {int(s['risky'])}]")


if __name__ == "__main__":
    main()
