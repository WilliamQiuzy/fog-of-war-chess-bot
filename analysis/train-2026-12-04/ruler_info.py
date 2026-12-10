#!/usr/bin/env python3
"""Who sees more?  Each team's view of the enemy's men and the enemy's view of its own, from the ruler shards.

    PYTHONPATH=~/fow-sprint/repo python ruler_info.py LEADERBOARD DATA_DIR [MIN_MOVES=3000] [US=Preface]

At each of a team's moves the shards hold the true board and what the mover was shown.  Per team:

  sees      the share of the enemy's men it has in view when it moves (kings and pawns included)
  is seen   the same for its opponents when they move against it: how much of the team they see
  edge      sees - is seen

by ply band as well, since everything is seen less early and more late; and across teams how these go with
rating and with the ruler's other figures (net a move, the opponents' fresh errors against the team, the share
of its own regret that is forgiven).  One-off analysis script.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ruler_chain import chains, figures, sums  # noqa: E402
from ruler_us import load  # noqa: E402

PLIES = (("all", 0, 9999), ("ply under 30", 0, 30), ("30 to 69", 30, 70), ("70 or more", 70, 9999))


def share(rows: dict[str, np.ndarray], mask: np.ndarray) -> float:
    men = rows["enemy"][mask].sum()
    return float((rows["enemy"][mask] - rows["hidden"][mask]).sum() / men) if men else float("nan")


def main() -> None:
    leaderboard, folder = Path(sys.argv[1]), Path(sys.argv[2])
    floor = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
    us = sys.argv[4] if len(sys.argv) > 4 else "Preface"
    rows = chains(load(folder, json.loads(leaderboard.read_text())["players"]))
    names = sorted({str(n) for n in np.unique(rows["team_name"]) if n}, key=lambda n: -float(np.nan_to_num(rows["team_rating"][rows["team_name"] == n][0])))
    print(f"{len(rows['regret'])} moves in {folder.name}; over all of them a mover sees {share(rows, np.ones(len(rows['regret']), dtype=bool)):.1%} of the enemy's men")
    print(f"\n  {'team':22s} rating | " + " | ".join(f"{label:>12s}: sees, is seen, edge" for label, _, _ in PLIES) + " | net a move | drawn | forgiven")
    table = []
    for team in names:
        own, their = rows["team_name"] == team, rows["opp_name"] == team
        if own.sum() < floor:
            continue
        cells, edges = [], []
        for _, low, high in PLIES:
            band = (rows["ply"] >= low) & (rows["ply"] < high)
            a, b = share(rows, own & band), share(rows, their & band)
            cells.append(f"            {a:5.1%}, {b:5.1%}, {a - b:+5.1%}")
            edges.append((a, b, a - b))
        f = figures(sums(rows, own, their))
        rating = float(rows["team_rating"][own][0])
        table.append((rating, edges[0][0], edges[0][1], edges[0][2], edges[2][2], f["net"], f["drawn"], f["forgiven"], f["returns"]))
        print(f"  {team[:22]:22s} {rating:6.0f} | " + " | ".join(cells) + f" |   {f['net']:+5.2f}%  | {f['drawn']:.2f}% |   {f['forgiven']:.0%}")
    if len(table) > 5:
        cols = [np.asarray(c) for c in zip(*table)]
        good = ~np.isnan(cols[0])
        r = lambda i, j: np.corrcoef(cols[i][good], cols[j][good])[0, 1]  # noqa: E731
        print(f"\n  across these teams: rating against sees {r(0, 1):+.2f}, is seen {r(0, 2):+.2f}, edge {r(0, 3):+.2f}, edge at ply 30-69 {r(0, 4):+.2f}")
        print(f"  edge against: net a move {r(3, 5):+.2f}, the opponents' fresh errors against the team {r(3, 6):+.2f}, own regret forgiven {r(3, 7):+.2f}, offers returned {r(3, 8):+.2f}")
        print(f"  is seen against: forgiven {r(2, 7):+.2f};  sees against: offers returned {r(1, 8):+.2f}")
    mine = rows["team_name"] == us
    if mine.any():
        version_of = {int(g): int(v) for g, v in zip(rows["game"][mine], rows["version"][mine])}
        ours = np.asarray([version_of.get(int(g), -1) for g in rows["game"]])
        print(f"\n  {us} by version:")
        for version in np.unique(rows["version"][mine]):
            own, their = mine & (rows["version"] == version), (rows["opp_name"] == us) & (ours == version)
            if own.sum() >= 500:
                print(f"    v{int(version)}: " + "; ".join(f"{label}: sees {share(rows, own & (rows['ply'] >= low) & (rows['ply'] < high)):.1%}, is seen {share(rows, their & (rows['ply'] >= low) & (rows['ply'] < high)):.1%}" for label, low, high in PLIES))


if __name__ == "__main__":
    main()
