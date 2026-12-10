"""How much of the other side each team sees when it moves (plies 20-99): share of the enemy's pieces and of its pawns
in view, from the opponent-model rows (teams by their rating in the leaderboard snapshot)."""
import glob, json, sys
from pathlib import Path
import numpy as np
HOME = Path.home()
board = json.loads((HOME / "fow/data/leaderboard-20261119T2223Z.json").read_text())
name = {round(float(p["rating"]), 3): str(p["name"]) for p in board["players"] if p.get("rating") is not None}
acc = {}
for path in sorted(glob.glob(str(HOME / "fow/data/oppdata/opp-*.npz")))[::3]:
    d = np.load(path)
    keep = (d["ply"] >= 20) & (d["ply"] < 100)
    tokens = d["tokens"][keep].astype(np.int32); rating = d["mover_rating"][keep]
    code = np.where((tokens >= 0) & (tokens < 1536), tokens % 24, -1)
    seen_piece = ((code >= 13) & (code <= 16)).sum(1); unseen_piece = ((code >= 19) & (code <= 22)).sum(1)   # knight..queen
    seen_pawn = (code == 12).sum(1); unseen_pawn = (code == 18).sum(1)
    exposed = ((code >= 7) & (code <= 10)).sum(1); hidden = ((code >= 1) & (code <= 4)).sum(1)                # own pieces the other side sees / does not
    for r in np.unique(rating):
        m = rating == r
        a = acc.setdefault(round(float(r), 3), np.zeros(7))
        a += [m.sum(), seen_piece[m].sum(), unseen_piece[m].sum(), seen_pawn[m].sum(), unseen_pawn[m].sum(), exposed[m].sum(), hidden[m].sum()]
rows = sorted(acc.items(), key=lambda kv: -kv[0])
print(f"{'team':22s} rating   moves | enemy pieces in view | enemy pawns in view | own pieces the enemy sees")
for r, a in rows:
    if a[0] >= 20000 and r >= 1650:
        print(f"{name.get(r, '?')[:22]:22s} {r:6.0f} {int(a[0]):7d} | {a[1] / max(1, a[1] + a[2]):6.1%} | {a[3] / max(1, a[3] + a[4]):6.1%} | {a[5] / max(1, a[5] + a[6]):6.1%}")
