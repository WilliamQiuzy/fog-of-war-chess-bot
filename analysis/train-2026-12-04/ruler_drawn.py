#!/usr/bin/env python3
"""Our versions against each rating band: fresh errors made and drawn, what is paid and cashed, large fresh errors.

    PYTHONPATH=~/fow-sprint/repo python ruler_drawn.py LEADERBOARD OURS_DIR [US=Preface]

ruler_chain.py's split (a move's regret after a move of regret b: miss = min(x, b), fresh = the rest; "answer" =
what the next move gives back) by our version and the opponent's rating band.  The question of the second v12
pass: the opponents' regret against v12 fell with our own -- is that only their misses of what we no longer
offer, or do they also make fewer errors of their own (fresh) against it?  Intervals: games resampled.
One-off analysis script.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ruler_chain import chains  # noqa: E402
from ruler_us import load  # noqa: E402

BANDS = [("under 1800", 0, 1800), ("1800-1899", 1800, 1900), ("1900+", 1900, 9999), ("all", 0, 9999)]
LARGE, RESAMPLES = 0.15, 1000


def table(rows: dict[str, np.ndarray], own: np.ndarray, their: np.ndarray) -> np.ndarray:
    """One line a game: own moves, own fresh, own answer, own large fresh; then the same four for the opponent."""
    games = np.unique(rows["game"][own | their])
    place = {game: i for i, game in enumerate(games)}
    out = np.zeros((len(games), 8))
    for mask, base in ((own, 0), (their, 4)):
        at = np.asarray([place[game] for game in rows["game"][mask]], dtype=np.int64)
        for column, values in enumerate((np.ones(mask.sum()), rows["fresh"][mask], rows["answer"][mask], rows["fresh"][mask] >= LARGE)):
            np.add.at(out[:, base + column], at, values)
    return out


def figures(t: np.ndarray) -> np.ndarray:
    s = t.sum(axis=0)
    n, m = max(s[0], 1), max(s[4], 1)
    paid, cashed = 100 * (s[1] - s[2]) / n, 100 * (s[5] - s[6]) / m
    return np.asarray([100 * s[1] / n, 1000 * s[3] / n, paid, 100 * s[5] / m, 1000 * s[7] / m, cashed, cashed - paid])


def main() -> None:
    leaderboard, folder = Path(sys.argv[1]), Path(sys.argv[2])
    us = sys.argv[3] if len(sys.argv) > 3 else "Preface"
    rows = chains(load(folder, json.loads(leaderboard.read_text())["players"]))
    rng = np.random.default_rng(11)
    print(f"{folder.name}: fresh errors by our version and the opponent's rating today (intervals: games resampled)")
    print("  band, version, games | own fresh a move, large fresh /1000, PAID a move || drawn (their fresh), their large fresh /1000, CASHED a move || net")
    for label, low, high in BANDS:
        for version in sorted(set(rows["version"][rows["team_name"] == us].tolist())):
            own = (rows["team_name"] == us) & (rows["version"] == version) & (rows["opp_rating"] >= low) & (rows["opp_rating"] < high)
            their = (rows["opp_name"] == us) & np.isin(rows["game"], np.unique(rows["game"][own]))   # the other side of the same games
            t = table(rows, own, their)
            if len(t) < 5:
                continue
            point = figures(t)
            draws = np.asarray([figures(t[rng.integers(0, len(t), len(t))]) for _ in range(RESAMPLES)])
            lo, hi = np.percentile(draws, 2.5, axis=0), np.percentile(draws, 97.5, axis=0)
            print(f"  {label:10s} v{version} {len(t):4d} | {point[0]:.2f}% ({lo[0]:.2f}..{hi[0]:.2f})  {point[1]:5.1f} ({lo[1]:.0f}..{hi[1]:.0f})  {point[2]:.2f}% ({lo[2]:.2f}..{hi[2]:.2f})"
                  f" || {point[3]:.2f}% ({lo[3]:.2f}..{hi[3]:.2f})  {point[4]:5.1f} ({lo[4]:.0f}..{hi[4]:.0f})  {point[5]:.2f}% ({lo[5]:.2f}..{hi[5]:.2f})"
                  f" || {point[6]:+.2f}% ({lo[6]:+.2f}..{hi[6]:+.2f})")


if __name__ == "__main__":
    main()
