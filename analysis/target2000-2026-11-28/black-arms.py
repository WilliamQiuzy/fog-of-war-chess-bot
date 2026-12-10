#!/usr/bin/env python3
"""A match in which only Black differs: what Black's opening did.

    python black-arms.py MATCH_DIR [...]

Bot A is the bot with the set-up, bot B the bot as it is, and both play White alike, so the games
A plays as White are the control.  Per folder: Black's score in the two arms against the same
White and their difference with its standard error; the same split by White's first move; in each
arm how much of the set-up stood after Black's first eight moves, who took back on d5, how often
the queen moved three times in those moves; failures, the lowest clocks and the set-up marks in
the bot logs (the referee keeps the last 16 KiB of a log, so long games show no opening lines).
Reads the replays, so it works while the match is still running.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

import chess

SETUP = ("c7c6", "d7d5", "c8f5", "e7e6", "b8d7", "g8f6")
OPENING_MOVES = 8  # Black's own moves looked at
ARMS = {False: "set-up (A is Black)", True: "as it is (B is Black)"}  # by "A is White"
MIN_GAMES = 12  # per arm, for a line of the split by White's first move


def black_points(result: str) -> float:
    return 0.5 if result == "1/2-1/2" else float(result == "0-1")


def opening(moves: list[str]) -> dict[str, object]:
    """What Black did in its first OPENING_MOVES moves of a game given as uci moves from the start."""
    board = chess.Board()
    built, queen_moves, took_d5 = set(), 0, None
    for ply, uci in enumerate(moves[:2 * OPENING_MOVES]):
        move = chess.Move.from_uci(uci)
        if ply % 2 == 1:
            piece = board.piece_at(move.from_square)
            if uci in SETUP:
                built.add(uci)
            if piece is not None and piece.piece_type == chess.QUEEN:
                queen_moves += 1
            if took_d5 is None and move.to_square == chess.D5 and board.piece_at(chess.D5) is not None and piece is not None:
                took_d5 = chess.piece_name(piece.piece_type)
        board.push(move)  # fog-of-war moves need not be legal chess; push does not check
    return {"built": len(built), "queen_moves": queen_moves, "took_d5": took_d5}


def setup_marks(replay: dict) -> tuple[int, int]:
    """Black's log lines in sight that carry the set-up mark: (lines with a set-up move, all such lines)."""
    played = marked = 0
    for text in str(replay.get("privateDiagnostics", {}).get("black", "")).splitlines():
        try:
            line = json.loads(text)
        except ValueError:
            continue
        if isinstance(line, dict) and "setup" in line:
            marked += 1
            played += line["setup"] != "-"
    return played, marked


def mean_error(values: list[float]) -> tuple[float, float]:
    if len(values) < 2:
        return (values[0] if values else float("nan")), float("nan")
    return statistics.fmean(values), statistics.stdev(values) / math.sqrt(len(values))


def elo(score: float) -> float:
    return -400.0 * math.log10(1.0 / score - 1.0)


def read(folder: Path) -> None:
    points: dict[bool, list[float]] = {True: [], False: []}
    by_first: dict[str, dict[bool, list[float]]] = defaultdict(lambda: {True: [], False: []})
    shape: dict[bool, list[dict[str, object]]] = {True: [], False: []}
    marks = {True: [0, 0], False: [0, 0]}
    failures: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    low = {"white": math.inf, "black set-up": math.inf, "black as it is": math.inf}
    plies = []
    for path in sorted(folder.glob("pair*.json")):
        try:
            replay = json.loads(path.read_text())
        except ValueError:  # still being written
            continue
        a_white = path.stem.endswith("-aw")
        frames = replay["frames"]
        moves = [frame["move"] for frame in frames[1:]]
        if not moves:
            continue
        score = black_points(replay["result"])
        points[a_white].append(score)
        by_first[moves[0]][a_white].append(score)
        shape[a_white].append(opening(moves))
        played, marked = setup_marks(replay)
        marks[a_white][0] += played
        marks[a_white][1] += marked
        reasons[replay["reason"]] += 1
        plies.append(len(moves))
        failed = replay.get("failedSide")
        if failed is not None:
            failures[f"{failed} ({'A' if (failed == 'white') == a_white else 'B'})"] += 1
        black_key = "black as it is" if a_white else "black set-up"
        for frame in frames:
            low["white"] = min(low["white"], frame["clocks"][0])
            low[black_key] = min(low[black_key], frame["clocks"][1])
    if not points[True] or not points[False]:
        print(f"{folder.name}: not both arms yet")
        return
    print(f"{folder.name}: {len(plies)} games, mean plies {statistics.fmean(plies):.0f}")
    stats = {a_white: mean_error(points[a_white]) for a_white in (False, True)}
    for a_white in (False, True):
        score, error = stats[a_white]
        draws = sum(value == 0.5 for value in points[a_white])
        print(f"  Black {ARMS[a_white]:24s} {score:6.1%} +- {error:.1%} of {len(points[a_white])} ({draws} draws)")
    gap = stats[False][0] - stats[True][0]
    gap_error = math.hypot(stats[False][1], stats[True][1])
    line = f"  set-up minus as-it-is: {gap:+.1%} +- {gap_error:.1%}"
    if gap_error > 0.0:
        line += f" ({gap / gap_error:+.1f} standard errors)"
    if all(0.0 < stats[arm][0] < 1.0 for arm in (False, True)):
        slope = [400.0 / math.log(10.0) * stats[arm][1] / (stats[arm][0] * (1.0 - stats[arm][0])) for arm in (False, True)]
        black_elo = elo(stats[False][0]) - elo(stats[True][0])
        line += (f"; as Black {black_elo:+.0f} +- {math.hypot(*slope):.0f} Elo, "
                 f"over both colours about {black_elo / 2:+.0f} +- {math.hypot(*slope) / 2:.0f}")
    print(line)
    print("  by White's first move (Black's score: set-up / as it is):")
    for first, arms in sorted(by_first.items(), key=lambda item: -len(item[1][True]) - len(item[1][False])):
        if min(len(arms[True]), len(arms[False])) >= MIN_GAMES:
            print(f"    {first}  {statistics.fmean(arms[False]):6.1%} of {len(arms[False]):3d}  /  "
                  f"{statistics.fmean(arms[True]):6.1%} of {len(arms[True]):3d}")
    for a_white in (False, True):
        rows = shape[a_white]
        took = Counter(row["took_d5"] for row in rows if row["took_d5"] is not None)
        print(f"  {ARMS[a_white]}: set-up moves standing after {OPENING_MOVES} moves "
              f"{statistics.fmean(row['built'] for row in rows):.2f} of {len(SETUP)} "
              f"(all six {sum(row['built'] == len(SETUP) for row in rows) / len(rows):.0%}, "
              f"four or more {sum(row['built'] >= 4 for row in rows) / len(rows):.0%}); "
              f"queen moved 3+ times {sum(row['queen_moves'] >= 3 for row in rows) / len(rows):.1%}; "
              f"first capture on d5 by {dict(took.most_common())}; "
              f"log lines with a set-up move {marks[a_white][0]} of {marks[a_white][1]} marked lines in sight")
    print(f"  failures {dict(failures) or 'none'}; endings {dict(reasons.most_common())}")
    print("  lowest clock: " + ", ".join(f"{name} {value:.1f} s" for name, value in low.items()))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        read(Path(name).expanduser())
