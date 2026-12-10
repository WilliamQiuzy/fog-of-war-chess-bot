"""What knowing the opponent is worth, team by team: held-out log-loss of the team-aware network within the
same-observation set and on unseen moves, told the team and not told.   python team-gain.py MODEL.pt"""
import json, sys
from pathlib import Path
import numpy as np, torch
from sprint.train import train_opp as T
HOME = Path.home()
device = torch.device("cuda")
data = T.load(HOME / "fow/data/oppdata", device, None)
model = T.load_model(Path(sys.argv[1]), device)
board = json.loads((HOME / "fow/data/leaderboard-20261119T2223Z.json").read_text())
name = {round(float(p["rating"]), 2): str(p["name"]) for p in board["players"] if p.get("rating") is not None}
held = torch.nonzero(data["game"] % T.HOLDOUT_EVERY == 0)[:, 0]
out = {}
with torch.no_grad():
    for named in (1.0, 0.0):
        losses = []
        for start in range(0, len(held), 8192):
            chunk = held[start:start + 8192]
            scores, real = T.batch_scores(model, data, chunk, named)
            same = (data["flags"][chunk] & 1).bool() & real
            losses.append(T.restricted(T.with_floor(torch.log_softmax(scores.float(), dim=1), real), same, data["played"][chunk]))
        out[named] = torch.cat(losses)
rating, quiet = data["rating"][held], data["quiet"][held]
print(f"{'team':22s} rating | rows | same-observation: told, not told, gain | unseen moves: told, not told, gain")
rows = []
for r in torch.unique(rating).tolist():
    m = rating == r
    if int(m.sum()) < 3000 or r < 1700:
        continue
    q = m & quiet
    rows.append((r, int(m.sum()), float(out[1.0][m].mean()), float(out[0.0][m].mean()), float(out[1.0][q].mean()), float(out[0.0][q].mean())))
for r, n, a, b, c, d in sorted(rows, reverse=True):
    print(f"{name.get(round(r, 2), '?')[:22]:22s} {r:6.0f} | {n:6d} | {a:.3f} {b:.3f} {b - a:+.3f} | {c:.3f} {d:.3f} {d - c:+.3f}")
