#!/usr/bin/env python3
"""Which bot of a local-arena match is first to be a piece up, and what the games then become.

    python first-piece.py MATCH_DIR [...]

A side is "a piece up" at the first ply where it leads by 3 or more in material (pawn 1, knight
and bishop 3, rook 5, queen 9) and still does two plies later.  Per match: how often A, B or
neither is first, A's score in each case, and the median ply of the first lead.  A bot whose
evaluation forgives lost material gives the first piece away more often.  One-off analysis script.
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}


def lead(board: str) -> int:
    """White's material less Black's."""
    return sum(VALUE[c.lower()] * (1 if c.isupper() else -1) for c in board if c.lower() in VALUE)


def read(folder: Path) -> None:
    cases: dict[str, list[float]] = defaultdict(list)
    plies: dict[str, list[int]] = defaultdict(list)
    after: dict[str, list[int]] = defaultdict(list)   # plies from the first lead to the end of the game
    final: dict[str, list[int]] = defaultdict(list)   # the leader's balance when the game ended
    for path in sorted(folder.glob("pair*.json")):
        try:
            replay = json.loads(path.read_text())
        except ValueError:
            continue
        a_white = path.stem.endswith("-aw")
        leads = [lead(frame["board"]) for frame in replay["frames"]]
        first, at = "neither", -1
        for ply in range(len(leads) - 2):
            if abs(leads[ply]) >= 3 and leads[ply] * leads[ply + 2] > 0 and abs(leads[ply + 2]) >= 3:
                first, at = ("A" if (leads[ply] > 0) == a_white else "B"), ply
                break
        result = replay["result"]
        score = 0.5 if result == "1/2-1/2" else float((result == "1-0") == a_white)
        cases[first].append(score)
        if at >= 0:
            plies[first].append(at)
            after[first].append(len(leads) - 1 - at)
            final[first].append(leads[-1] if (first == "A") == a_white else -leads[-1])
    games = sum(len(v) for v in cases.values())
    print(f"{folder.name}: {games} games")
    for who in ("A", "B", "neither"):
        if cases[who]:
            where = (f", median ply {statistics.median(plies[who]):.0f}; then {statistics.median(after[who]):.0f} plies to the end, "
                     f"the leader's balance at the end a median {statistics.median(final[who]):+.0f}") if plies[who] else ""
            won, drawn = sum(x == 1.0 for x in cases[who]), sum(x == 0.5 for x in cases[who])
            print(f"  first a piece up: {who:7s} {len(cases[who]) / games:5.1%} of games, A then scores {statistics.fmean(cases[who]):5.1%} "
                  f"(A wins {won}, draws {drawn}, B wins {len(cases[who]) - won - drawn}){where}")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        read(Path(name).expanduser())
