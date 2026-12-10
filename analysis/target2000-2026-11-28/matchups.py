#!/usr/bin/env python3
"""Strength of every team's CURRENT version from the arena's head-to-head table.

    matchups.py MATCHUPS.json LEADERBOARD.json [TEAM ...]

Fits one rating per team to the table (logistic model, a draw is half a win, the Elo scale, the
mean pinned to the ladder ratings' mean over the same teams) and prints it next to the ladder
rating.  For each TEAM named, prints its score against every opponent beside ours.
"""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path

US = "Preface"
MIN_GAMES = 30  # a team needs this many games in the table to be fitted


def expected(own: float, other: float) -> float:
    return 1.0 / (1.0 + 10.0 ** ((other - own) / 400.0))


def main() -> int:
    cells = json.loads(Path(sys.argv[1]).read_text())
    board = json.loads(Path(sys.argv[2]).read_text())["players"]
    name = {player["id"]: player["name"] for player in board}
    ladder = {player["name"]: player["rating"] for player in board if player.get("rating")}
    games: dict[tuple[str, str], list[float]] = {}
    for cell in cells:
        row, column = name.get(cell["row"]), name.get(cell["column"])
        if row is None or column is None:
            continue
        count = cell["wins"] + cell["losses"] + cell["draws"]
        if count:
            games[(row, column)] = [count, cell["wins"] + 0.5 * cell["draws"]]
    totals: dict[str, float] = defaultdict(float)
    for (row, _), (count, _) in games.items():
        totals[row] += count
    teams = sorted(team for team, count in totals.items() if count >= MIN_GAMES and team in ladder)
    pairs = [(row, column, count, points) for (row, column), (count, points) in games.items()
             if row in teams and column in teams and row < column]
    rating = {team: ladder[team] for team in teams}
    for _ in range(4000):
        gradient: dict[str, float] = defaultdict(float)
        weight: dict[str, float] = defaultdict(float)
        for row, column, count, points in pairs:
            e = expected(rating[row], rating[column])
            gradient[row] += points - count * e
            gradient[column] -= points - count * e
            weight[row] += count * e * (1 - e)
            weight[column] += count * e * (1 - e)
        for team in teams:
            rating[team] += 0.5 * gradient[team] / max(weight[team], 1e-9) * 400.0 / math.log(10)
    shift = sum(ladder[team] for team in teams) / len(teams) - sum(rating.values()) / len(teams)
    rating = {team: value + shift for team, value in rating.items()}
    error = {}
    for team in teams:
        info = sum(count * expected(rating[row], rating[column]) * (1 - expected(rating[row], rating[column]))
                   for row, column, count, _ in pairs if team in (row, column))
        error[team] = 400.0 / math.log(10) / math.sqrt(max(info, 1e-9))
    print(f"{len(teams)} teams, {int(sum(count for _, _, count, _ in pairs))} games between current versions")
    print("place  team                        fitted  +-   ladder  fitted-ladder  games")
    for place, team in enumerate(sorted(teams, key=lambda t: -rating[t]), 1):
        print(f"{place:3d}    {team[:26]:26s} {rating[team]:6.0f}  {error[team]:3.0f}  {ladder[team]:6.0f}  {rating[team] - ladder[team]:+6.0f}       {int(totals[team]):5d}")
    for team in sys.argv[3:]:
        print(f"\n-- {team} ({rating.get(team, float('nan')):.0f}) against each opponent, beside {US} ({rating[US]:.0f})")
        rows = []
        for other in teams:
            if other in (team, US):
                continue
            theirs, ours = games.get((team, other)), games.get((US, other))
            if theirs and ours and theirs[0] >= 8 and ours[0] >= 8:
                rows.append((rating[other], other, theirs[1] / theirs[0], theirs[0], ours[1] / ours[0], ours[0]))
        gain = 0.0
        for their, other, score, count, our_score, our_count in sorted(rows, reverse=True):
            gain += (score - our_score) * our_count
            print(f"{other[:26]:26s} {their:6.0f}  {team[:10]:10s} {score:5.3f} of {int(count):4d}   {US} {our_score:5.3f} of {int(our_count):4d}   diff {score - our_score:+6.3f}")
        direct = games.get((US, team))
        print(f"with {team}'s scores on our own game counts we would have {gain:+.1f} points; head to head we score "
              f"{direct[1] / direct[0]:.3f} of {int(direct[0])}" if direct else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
