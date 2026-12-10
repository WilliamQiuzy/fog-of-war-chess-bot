#!/usr/bin/env python3
"""Are a team's men guarded?  From the ruler shards' true boards, at the moments the OTHER side is to move.

    PYTHONPATH=~/fow-sprint/repo python ruler_guard.py LEADERBOARD DATA_DIR [EVERY=3] [MIN_POSITIONS=800] [US=Preface]

Per team, over the positions in which its opponent is about to move (every EVERY-th one): how many men it has
(kings left out), what share of its pieces (knight or more) and of its pawns another of its men defends, how
many of its men the mover attacks (targets), what share of those targets is defended (a capture there runs
into a recapture), and what share of the targets' defenders the mover can see none of ("looks free, is not").
Then how these go with rating and with the errors in sight that opponents make against the team.
One-off analysis script.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import chess
import numpy as np

PIECE = {1: chess.PAWN, 2: chess.KNIGHT, 3: chess.BISHOP, 4: chess.ROOK, 5: chess.QUEEN, 6: chess.KING}


def main() -> None:
    leaderboard, folder = Path(sys.argv[1]), Path(sys.argv[2])
    every = int(sys.argv[3]) if len(sys.argv) > 3 else 3
    floor = int(sys.argv[4]) if len(sys.argv) > 4 else 800
    us = sys.argv[5] if len(sys.argv) > 5 else "Preface"
    players = json.loads(leaderboard.read_text())["players"]
    index = json.loads((folder / "teams.json").read_text())
    name = {index[p["id"]]: p["name"] for p in players if p["id"] in index}
    rating = {index[p["id"]]: float(p["rating"]) for p in players if p["id"] in index and p.get("rating") is not None}
    mine = next((i for i, n in name.items() if n == us), -1)
    tally = defaultdict(lambda: np.zeros(10))
    for path in sorted(folder.glob("ds-*.npz")):
        with np.load(path) as data:
            boards, latest, owner, version, opp_version = data["board"], data["obs"][:, -1, :], data["opp"], data["version"], data["opp_version"]
            for i in range(0, len(boards), every):
                position = chess.Board(None)
                for sq in np.flatnonzero(boards[i]):
                    code = int(boards[i][sq])
                    position.set_piece_at(int(sq), chess.Piece(PIECE[code if code <= 6 else code - 6], chess.WHITE if code <= 6 else chess.BLACK))
                key = (int(owner[i]), int(opp_version[i]) if int(owner[i]) == mine else -1)
                t = tally[key]
                t[0] += 1
                for sq in np.flatnonzero(boards[i] >= 7):
                    code = int(boards[i][sq]) - 6
                    if code == 6:
                        continue
                    guards = [g for g in position.attackers(chess.BLACK, int(sq))]
                    piece = code >= 2
                    t[1 if piece else 3] += 1
                    t[2 if piece else 4] += bool(guards)
                    if position.attackers(chess.WHITE, int(sq)):
                        t[5] += 1
                        t[6] += bool(guards)
                        if guards:
                            t[7] += not any(8 <= latest[i][g] <= 13 for g in guards)
                        t[8] += 8 <= latest[i][sq] <= 13
    print(f"{folder.name}, every {every}th position; a team's men when the other side is to move")
    print(f"  {'team':22s} rating | positions | pieces: n, guarded | pawns: n, guarded | targets a position | targets guarded | of those, no guard in the mover's view")
    table = []
    for (team, version), t in sorted(tally.items(), key=lambda item: -rating.get(item[0][0], 0.0)):
        if t[0] < floor:
            continue
        label = name.get(team, str(team)) + (f" v{version}" if version >= 0 else "")
        table.append((rating.get(team, np.nan), t[2] / t[1], t[4] / t[3], t[5] / t[0], t[6] / t[5], t[7] / max(t[6], 1)))
        print(f"  {label[:22]:22s} {rating.get(team, float('nan')):6.0f} | {int(t[0]):8d} |   {t[1] / t[0]:4.2f}, {t[2] / t[1]:5.1%}   |  {t[3] / t[0]:4.2f}, {t[4] / t[3]:5.1%}  |"
              f"       {t[5] / t[0]:4.2f}         |     {t[6] / t[5]:5.1%}      |      {t[7] / max(t[6], 1):5.1%}")
    cols = [np.asarray(c) for c in zip(*table)]
    good = ~np.isnan(cols[0])
    labels = ("pieces guarded", "pawns guarded", "targets a position", "targets guarded", "guards unseen")
    print("  rating against: " + "; ".join(f"{label} {np.corrcoef(cols[0][good], cols[i + 1][good])[0, 1]:+.2f}" for i, label in enumerate(labels)))


if __name__ == "__main__":
    main()
