#!/usr/bin/env python3
"""The errors in sight by kind, made by each team and made AGAINST each team.  No network: true boards only.

    PYTHONPATH=~/fow-sprint/repo python ruler_kinds.py LEADERBOARD DATA_DIR [MIN_MOVES=3000] [US=Preface]

An error in sight: fresh regret 0.10+ (over what the move before offered) after which the reply can win a pawn
or more by a capture at once, or take the king.  Kinds as in insight.py: king (left to be taken); walk-unseen
(the moved man lands on a square an enemy man attacks and the mover sees none of the attackers); walk-seen;
other (the capture is elsewhere).  Per team, a 1000 moves: those it makes, and those its opponents make against
it; then how each goes with rating.  One-off analysis script.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from insight import ERROR, PAWN, STEPS, UNKNOWN, attackers  # noqa: E402

KINDS = ("king", "walk-unseen", "walk-seen", "other")


def main() -> None:
    leaderboard, folder = Path(sys.argv[1]), Path(sys.argv[2])
    floor = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
    us = sys.argv[4] if len(sys.argv) > 4 else "Preface"
    players = json.loads(leaderboard.read_text())["players"]
    index = json.loads((folder / "teams.json").read_text())
    name = {index[p["id"]]: p["name"] for p in players if p["id"] in index}
    rating = {index[p["id"]]: float(p["rating"]) for p in players if p["id"] in index and p.get("rating") is not None}
    mine = next((i for i, n in name.items() if n == us), -1)
    made, faced = defaultdict(lambda: np.zeros(6)), defaultdict(lambda: np.zeros(6))   # [moves, king, walk-unseen, walk-seen, other, size of walk-unseen]
    for path in sorted(folder.glob("ds-*.npz")):
        with np.load(path) as data:
            flat, truth, pointer = data["legal_flat"].astype(np.int64), data["legal_truth"].astype(np.int64), data["legal_ptr"].astype(np.int64)
            n = len(pointer) - 1
            owner = np.repeat(np.arange(n), np.diff(pointer))
            known = truth != UNKNOWN
            best = np.full(n, -1, dtype=np.int64)
            np.maximum.at(best, owner[known], truth[known])
            hit = flat == (data["move_from"].astype(np.int64) * 64 + data["move_to"].astype(np.int64))[owner]
            played, hang = np.full(n, UNKNOWN, dtype=np.int64), np.zeros(n, dtype=np.int64)
            played[owner[hit]] = truth[hit]
            hang[owner[hit]] = data["legal_hang"].astype(np.int64)[hit] * 4
            good = (best >= 0) & (played != UNKNOWN)
            regret = np.where(good, (best - played) / STEPS, 0.0)
            game, ply = data["game"], data["ply"].astype(np.int64)
            before, follows = np.zeros(n), np.zeros(n, dtype=bool)
            follows[1:] = (game[1:] == game[:-1]) & (ply[1:] == ply[:-1] + 1)
            before[follows] = regret[:-1][follows[1:]]
            fresh = regret - np.minimum(regret, before)
            team, opp, version, opp_version = data["team"], data["opp"], data["version"], data["opp_version"]
            to, loses, board, latest, danger = data["move_to"].astype(np.int64), data["move_loses"], data["board"], data["obs"][:, -1, :], data["danger"]
            key_made = [(int(t), int(v) if int(t) == mine else -1) for t, v in zip(team, version)]
            key_faced = [(int(o), int(v) if int(o) == mine else -1) for o, v in zip(opp, opp_version)]
            for i in np.flatnonzero(good):
                made[key_made[i]][0] += 1
                faced[key_faced[i]][0] += 1
                if not (fresh[i] >= ERROR and (hang[i] >= PAWN or loses[i])):
                    continue
                if loses[i]:
                    kind = 1
                elif danger[i, to[i]]:
                    kind = 3 if any(8 <= latest[i][sq] <= 13 for sq in attackers(board[i], int(to[i]))) else 2
                else:
                    kind = 4
                made[key_made[i]][kind] += 1
                faced[key_faced[i]][kind] += 1
                if kind == 2:
                    made[key_made[i]][5] += fresh[i]
                    faced[key_faced[i]][5] += fresh[i]
    print(f"{folder.name}: errors in sight a 1000 moves, by kind (king / walk into unseen fire / walk into seen fire / capture elsewhere)")
    print(f"  {'team':22s} rating |  it makes: king  walk-unseen  walk-seen  other |  made against it: king  walk-unseen  walk-seen  other | walk-unseen: against minus own")
    table = []
    for key in sorted(made, key=lambda k: -rating.get(k[0], 0.0)):
        a, b = made[key], faced[key]
        if a[0] < floor:
            continue
        label = name.get(key[0], str(key[0])) + (f" v{key[1]}" if key[1] >= 0 else "")
        x, y = 1000 * a[1:5] / a[0], 1000 * b[1:5] / max(b[0], 1)
        table.append((rating.get(key[0], np.nan), *x, *y))
        print(f"  {label[:22]:22s} {rating.get(key[0], float('nan')):6.0f} |            {x[0]:4.1f}     {x[1]:5.1f}       {x[2]:4.1f}     {x[3]:5.1f} |"
              f"                   {y[0]:4.1f}     {y[1]:5.1f}       {y[2]:4.1f}     {y[3]:5.1f} |      {y[1] - x[1]:+5.1f}")
    cols = [np.asarray(c) for c in zip(*table)]
    good = ~np.isnan(cols[0])
    labels = ("own king", "own walk-unseen", "own walk-seen", "own other", "against: king", "against: walk-unseen", "against: walk-seen", "against: other")
    print("  rating against: " + "; ".join(f"{label} {np.corrcoef(cols[0][good], cols[i + 1][good])[0, 1]:+.2f}" for i, label in enumerate(labels)))


if __name__ == "__main__":
    main()
