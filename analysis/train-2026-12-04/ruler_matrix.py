#!/usr/bin/env python3
"""Errors in sight by who moves AND who replies: is a strong team forgiven more, or does it only meet other repliers?

    PYTHONPATH=~/fow-sprint/repo python ruler_matrix.py LEADERBOARD DATA_DIR [US=Preface]

ruler_kind.py's error in sight (fresh regret 0.10+ after which the reply can win a pawn or more by a capture at
once, or take the king), cut by the mover's group (rows) and the replier's rating band (columns).  A cell: the
mover's moves in such games, errors in sight a 1000 of them, the share of their size the reply gives back, and
what is left as cost a move.  Then the same for the errors out of sight.  One-off analysis script.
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
BANDS = (("2000+", 2000, 9999), ("1900-1999", 1900, 2000), ("1800-1899", 1800, 1900), ("under 1800", 1, 1800))
TEAMS = ("Greek Gift", "Farsight", "Knight Vision", "duck", "Foggy Fischer")


def cell(rows: dict[str, np.ndarray], mask: np.ndarray, kind: np.ndarray) -> str:
    n, pick = int(mask.sum()), mask & kind
    if n < 800 or pick.sum() < 8:
        return f"{n:6d}      -              "
    fresh, answer = rows["fresh"][pick], np.minimum(rows["answer"][pick], rows["fresh"][pick])
    return f"{n:6d} {1000 * pick.sum() / n:5.1f} {answer.sum() / fresh.sum():4.0%} {100 * (fresh - answer).sum() / n:5.2f}%"


def main() -> None:
    leaderboard, folder = Path(sys.argv[1]), Path(sys.argv[2])
    us = sys.argv[3] if len(sys.argv) > 3 else "Preface"
    rows = chains(load(folder, json.loads(leaderboard.read_text())["players"]))
    error = rows["fresh"] >= ERROR
    seen = error & ((rows["hang"] >= PAWN) | rows["move_loses"])
    rating, opp_rating = np.nan_to_num(rows["team_rating"]), np.nan_to_num(rows["opp_rating"])
    name, opp_name = rows["team_name"], rows["opp_name"]
    movers = [(team, name == team) for team in TEAMS if (name == team).sum() >= 3000]
    movers += [(label, (rating >= low) & (rating < high) & (name != us)) for label, low, high in BANDS]
    movers += [(f"{us} v{int(v)}", (name == us) & (rows["version"] == v)) for v in np.unique(rows["version"][name == us]) if ((name == us) & (rows["version"] == v)).sum() >= 500]
    repliers = [(label, (opp_rating >= low) & (opp_rating < high)) for label, low, high in BANDS] + [("all", np.ones(len(rating), dtype=bool))]
    for title, kind in (("IN SIGHT of the reply", seen), ("OUT OF SIGHT", error & ~seen)):
        print(f"\n=== fresh errors {title}, {folder.name}: the mover's moves | errors a 1000 | given back | cost a move")
        print(f"  {'mover':16s} | " + " | ".join(f"reply by {label:16s}" for label, _ in repliers))
        for label, mask in movers:
            print(f"  {label[:16]:16s} | " + " | ".join(cell(rows, mask & other, kind) for _, other in repliers))
    print("\n=== the same errors in sight, from the replier's side: how much each band of repliers gives back, whoever moved")
    for label, other in repliers[:-1]:
        pick = seen & other
        fresh, answer = rows["fresh"][pick], np.minimum(rows["answer"][pick], rows["fresh"][pick])
        print(f"  reply by {label:10s}: {int(pick.sum()):5d} errors in sight, gives back {answer.sum() / fresh.sum():4.0%}")


if __name__ == "__main__":
    main()
