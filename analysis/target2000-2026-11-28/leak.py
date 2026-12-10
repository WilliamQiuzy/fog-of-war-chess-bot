#!/usr/bin/env python3
"""Where the live version's ladder points go, measured against a target rating.

    leak.py SUMMARY.json VERSION [TARGET]

Reads the rows written by ``sprint.arena.ladder`` (one per game: opponent, its present rating,
colour, points, ending) and prints, for the games of VERSION: the performance rating, the score
by opponent band and colour, the trend over time, how losses ended, and per opponent the points
short of what a TARGET-rated team would be expected to score against it.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

BANDS = ((2050.0, "2050+"), (1950.0, "1950-2049"), (1850.0, "1850-1949"), (1700.0, "1700-1849"),
         (float("-inf"), "below 1700"))


def expected(own: float, other: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((other - own) / 400.0))


def performance(rows: list[dict]) -> tuple[float, float]:
    """Rating at which the expected points equal the points made, and its standard error."""
    points = sum(row["points"] for row in rows)
    low, high = 800.0, 3200.0
    for _ in range(60):
        middle = (low + high) / 2.0
        if sum(expected(middle, row["opponent_rating"]) for row in rows) < points:
            low = middle
        else:
            high = middle
    rating = (low + high) / 2.0
    slope = sum(e * (1.0 - e) for e in (expected(rating, row["opponent_rating"]) for row in rows)) * math.log(10) / 400.0
    spread = math.sqrt(sum((row["points"] - expected(rating, row["opponent_rating"])) ** 2 for row in rows))
    return rating, spread / slope if slope else float("nan")


def band(rating: float) -> str:
    return next(name for floor, name in BANDS if rating >= floor)


def line(name: str, rows: list[dict], target: float) -> str:
    games = len(rows)
    points = sum(row["points"] for row in rows)
    wins = sum(row["points"] == 1.0 for row in rows)
    draws = sum(row["points"] == 0.5 for row in rows)
    need = sum(expected(target, row["opponent_rating"]) for row in rows)
    return (f"{name:28s} n={games:4d}  +{wins:3d} ={draws:3d} -{games - wins - draws:3d}  score {points / games:5.3f}"
            f"  a {target:.0f} team expects {need / games:5.3f}  short {need - points:+6.1f}")


def main() -> int:
    data = json.loads(Path(sys.argv[1]).read_text())
    version = int(sys.argv[2])
    target = float(sys.argv[3]) if len(sys.argv) > 3 else 2000.0
    rows = [row for row in data["games"] if row["version"] == version and row["opponent_rating"]]
    rows.sort(key=lambda row: row["created"])
    rating, error = performance(rows)
    print(f"version {version}: {len(rows)} games from {rows[0]['created'][:16]} to {rows[-1]['created'][:16]}")
    print(f"performance {rating:.0f} +- {error:.0f} (opponents at their present ratings)")
    print(line("all", rows, target))
    print("\n-- by colour")
    for colour in ("white", "black"):
        print(line(colour, [row for row in rows if row["colour"] == colour], target))
    print("\n-- by opponent band, then band x colour")
    for _, name in BANDS:
        group = [row for row in rows if band(row["opponent_rating"]) == name]
        if group:
            print(line(name, group, target))
    for _, name in BANDS:
        for colour in ("white", "black"):
            group = [row for row in rows if band(row["opponent_rating"]) == name and row["colour"] == colour]
            if group:
                print(line(f"{name} {colour}", group, target))
    print("\n-- over time (quarters of the games)")
    quarter = max(1, len(rows) // 4)
    for start in range(0, len(rows), quarter):
        part = rows[start:start + quarter]
        if len(part) < quarter // 2:
            break
        value, spread = performance(part)
        print(f"{part[0]['created'][5:16]} .. {part[-1]['created'][5:16]}  n={len(part):4d}  score {sum(r['points'] for r in part) / len(part):5.3f}  performance {value:.0f} +- {spread:.0f}")
    print("\n-- how the losses ended")
    endings: dict[str, int] = defaultdict(int)
    for row in rows:
        if row["points"] == 0.0:
            endings[row["ending"]] += 1
    for name, count in sorted(endings.items(), key=lambda item: -item[1]):
        print(f"{count:4d}  {name}")
    draws: dict[str, int] = defaultdict(int)
    for row in rows:
        if row["points"] == 0.5:
            draws[row["ending"]] += 1
    print("draws:", dict(draws))
    print(f"\n-- per opponent, sorted by points short of a {target:.0f} team")
    by_team: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_team[row["opponent"]].append(row)
    table = []
    for name, group in by_team.items():
        points = sum(row["points"] for row in group)
        need = sum(expected(target, row["opponent_rating"]) for row in group)
        white = [row for row in group if row["colour"] == "white"]
        black = [row for row in group if row["colour"] == "black"]
        table.append((need - points, name, group[0]["opponent_rating"], len(group), points,
                      sum(r["points"] for r in white), len(white), sum(r["points"] for r in black), len(black), need))
    for short, name, their, games, points, wp, wn, bp, bn, need in sorted(table, reverse=True):
        print(f"{name[:26]:26s} {their:6.0f}  n={games:3d}  score {points / games:5.3f} (W {wp:4.1f}/{wn:2d}  B {bp:4.1f}/{bn:2d})"
              f"  expects {need / games:5.3f}  short {short:+5.1f}")
    print(f"\nmean seconds a move {sum(r['seconds_per_move'] for r in rows) / len(rows):.2f}; mean plies {sum(r['plies'] for r in rows) / len(rows):.0f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
