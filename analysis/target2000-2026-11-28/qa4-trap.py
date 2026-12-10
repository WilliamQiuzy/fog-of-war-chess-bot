#!/usr/bin/env python3
"""The early queen check on a4 as White (c-pawn out, then d1a4) in the replay archive: who falls for it.

    python qa4-trap.py [SINCE=2026-11-10]

A game counts when White played d1a4 among its first four moves.  "Quick" = White took the king
within the first twelve plies.  Per Black team (ten or more such games): games, quick wins, White's
score, and for comparison the score of the same White teams against that Black team without the
queen move.  Then the totals by the rating band of the Black team.  One-off analysis script.
"""
from __future__ import annotations

import glob
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path.home() / "fow-sprint"
SINCE = sys.argv[1] if len(sys.argv) > 1 else "2026-11-10"
POINTS = {"1-0": 1.0, "0-1": 0.0, "1/2-1/2": 0.5}


def main() -> None:
    board = json.loads(sorted(ROOT.glob("data/leaderboard-*.json"))[-1].read_text())
    rating = {p["name"]: p.get("rating") or 1500.0 for p in board["players"]}
    trap = defaultdict(list)    # black team -> [(white team, points, quick)]
    plain = defaultdict(list)   # (white team, black team) -> points
    for path in sorted(glob.glob(str(ROOT / "data/replays/compact-*.jsonl.gz"))):
        with gzip.open(path, "rt") as source:
            for line in source:
                game = json.loads(line)
                if game["result"] not in POINTS or game["createdAt"][:10] < SINCE or len(game["moves"]) < 4:
                    continue
                own = game["moves"][0:8:2]
                points = POINTS[game["result"]]
                if "d1a4" in own:
                    quick = game["result"] == "1-0" and game["plies"] <= 12 and "capturable" in game["reason"]
                    trap[game["black"]].append((game["white"], points, quick))
                else:
                    plain[(game["white"], game["black"])].append(points)
    print(f"since {SINCE}: {sum(len(v) for v in trap.values())} games with d1a4 in White's first four moves")
    print("black team                    rating  games  quick wins  White scores   same Whites without it")
    bands = defaultdict(lambda: [0, 0, 0.0, 0.0, 0])
    for black, rows in sorted(trap.items(), key=lambda item: -len(item[1])):
        whites = {white for white, _, _ in rows}
        others = [p for white in whites for p in plain.get((white, black), [])]
        score = sum(p for _, p, _ in rows) / len(rows)
        quick = sum(q for _, _, q in rows)
        band = int(rating.get(black, 1500.0) // 100 * 100)
        bands[band][0] += len(rows); bands[band][1] += quick; bands[band][2] += sum(p for _, p, _ in rows)
        bands[band][3] += sum(others); bands[band][4] += len(others)
        if len(rows) >= 10:
            base = f"{sum(others) / len(others):6.1%} of {len(others)}" if others else "     -"
            print(f"{black[:28]:28s}  {rating.get(black, 1500.0):6.0f}  {len(rows):5d}  {quick:5d} {quick / len(rows):5.0%}   {score:6.1%}        {base}")
    print("by the Black team's rating band:")
    for band in sorted(bands):
        games, quick, points, other_points, other_games = bands[band]
        base = f"{other_points / other_games:6.1%} of {other_games}" if other_games else "     -"
        print(f"  {band}-{band + 99}: {games:5d} games, quick wins {quick / games:5.1%}, White scores {points / games:6.1%}; without it {base}")


if __name__ == "__main__":
    main()
