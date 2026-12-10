#!/usr/bin/env python3
"""The mirror of ruler_kind.py: the fresh errors a team's OPPONENTS make against it, by whether the team could see the gain.

    PYTHONPATH=~/fow-sprint/repo python ruler_kind_vs.py LEADERBOARD DATA_DIR [US=Preface]

For the moves played AGAINST a group: fresh errors of 0.10+ a 1000 of those moves, in sight of the group's
reply (it can win a pawn or more by a capture at once, or take the king) and out of sight; their mean size;
how much of them the group gives back (its misses); and what the group collects of them, a move.
One-off analysis script.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ruler_chain import chains  # noqa: E402
from ruler_kind import ERROR, PAWN, cell  # noqa: E402
from ruler_us import load  # noqa: E402


def main() -> None:
    leaderboard, folder = Path(sys.argv[1]), Path(sys.argv[2])
    us = sys.argv[3] if len(sys.argv) > 3 else "Preface"
    rows = chains(load(folder, json.loads(leaderboard.read_text())["players"]))
    error = rows["fresh"] >= ERROR
    seen = error & ((rows["hang"] >= PAWN) | rows["move_loses"])
    unseen = error & ~seen
    facing, rating = rows["opp_name"], np.nan_to_num(rows["opp_rating"])
    groups = []
    mine = rows["team_name"] == us
    if mine.any():
        version_of = {int(g): int(v) for g, v in zip(rows["game"][mine], rows["version"][mine])}
        ours = np.asarray([version_of.get(int(g), -1) for g in rows["game"]])
        for version in np.unique(rows["version"][mine]):
            mask = (facing == us) & (ours == version)
            if mask.sum() >= 500:
                groups.append((f"against {us} v{int(version)}", mask))
    for team in ("Greek Gift", "Farsight", "Knight Vision", "Foggy Fischer", "duck", "Team 319"):
        if (facing == team).sum() >= 3000:
            groups.append((f"against {team}", facing == team))
    for label, low, high in (("against 2000+", 2000, 9999), ("against 1900-1999", 1900, 2000), ("against 1800-1899", 1800, 1900), ("against under 1800", 1, 1800)):
        mask = (rating >= low) & (rating < high) & (facing != us)
        if mask.sum() >= 3000:
            groups.append((label, mask))
    print(f"{len(rows['regret'])} judged moves in {folder.name}")
    print(f"  {'the moves played':24s} | moves  | fresh errors IN SIGHT of the group's reply (back = the group misses) | fresh errors OUT OF SIGHT")
    for label, mask in groups:
        print(f"  {label:24s} | {int(mask.sum()):6d} | {cell(rows, mask, seen):58s}         | {cell(rows, mask, unseen):58s}")


if __name__ == "__main__":
    main()
