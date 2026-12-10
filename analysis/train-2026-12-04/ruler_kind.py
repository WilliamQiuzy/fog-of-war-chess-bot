#!/usr/bin/env python3
"""Which fresh errors are paid for?  The truth ruler's errors by whether the reply could SEE the gain.

    PYTHONPATH=~/fow-sprint/repo python ruler_kind.py LEADERBOARD DATA_DIR [US=Preface]

A fresh error here is a move whose regret exceeds what the move before had offered by ERROR (0.10) or more
(ruler_chain.py's split).  It is "in sight" when the reply can win a pawn or more by a capture at once (the
shards' legal_hang: in fog a capture one can make is a capture one sees) or the king is left to be taken, and
"out of sight" otherwise (a deeper line, a quiet refutation, a threat the other side has no way to know of).
Per group: how many a 1000 moves, their mean size, how much of them the reply gives back, and what they cost
a move after that.  Groups: our versions, some teams, the rating bands.  One-off analysis script.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ruler_chain import chains  # noqa: E402
from ruler_us import load  # noqa: E402

ERROR, PAWN = 0.10, 100


def cell(rows: dict[str, np.ndarray], mask: np.ndarray, kind: np.ndarray) -> str:
    n = max(int(mask.sum()), 1)
    pick = mask & kind
    fresh, answer = rows["fresh"][pick], np.minimum(rows["answer"][pick], rows["fresh"][pick])
    if pick.sum() < 20:
        return f"{1000 * pick.sum() / n:5.1f} /1000      -      "
    return f"{1000 * pick.sum() / n:5.1f} /1000, size {100 * fresh.mean():4.1f}%, back {answer.sum() / fresh.sum():4.0%}, costs {100 * (fresh - answer).sum() / n:4.2f}%"


def main() -> None:
    leaderboard, folder = Path(sys.argv[1]), Path(sys.argv[2])
    us = sys.argv[3] if len(sys.argv) > 3 else "Preface"
    rows = chains(load(folder, json.loads(leaderboard.read_text())["players"]))
    error = rows["fresh"] >= ERROR
    seen = error & ((rows["hang"] >= PAWN) | rows["move_loses"])
    unseen = error & ~seen
    small = ~error
    rating, name = np.nan_to_num(rows["team_rating"]), rows["team_name"]
    groups = []
    mine = name == us
    for version in np.unique(rows["version"][mine]) if mine.any() else ():
        if (mine & (rows["version"] == version)).sum() >= 500:
            groups.append((f"{us} v{int(version)}", mine & (rows["version"] == version)))
    for team in ("Greek Gift", "Farsight", "Knight Vision", "Foggy Fischer", "duck", "Team 319"):
        if (name == team).sum() >= 3000:
            groups.append((team, name == team))
    for label, low, high in (("2000+", 2000, 9999), ("1900-1999", 1900, 2000), ("1800-1899", 1800, 1900), ("under 1800", 1, 1800)):
        mask = (rating >= low) & (rating < high) & ~mine
        if mask.sum() >= 3000:
            groups.append((label, mask))
    print(f"{len(rows['regret'])} judged moves in {folder.name}; fresh errors of {ERROR:.2f}+: {1000 * error.mean():.1f} a 1000 moves, {seen.sum() / max(error.sum(), 1):.0%} of them in sight")
    print(f"  {'group':18s} | moves  | fresh errors IN SIGHT of the reply                          | fresh errors OUT OF SIGHT                                  | all smaller fresh regret, a move")
    for label, mask in groups:
        rest = rows["fresh"][mask & small].sum() / max(mask.sum(), 1)
        print(f"  {label:18s} | {int(mask.sum()):6d} | {cell(rows, mask, seen):58s} | {cell(rows, mask, unseen):58s} | {100 * rest:.2f}%")


if __name__ == "__main__":
    main()
