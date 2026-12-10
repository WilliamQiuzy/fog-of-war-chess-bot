"""Shape of our ladder games of one version: material when it ended, who was first a piece up, castling."""
import json, sys
from pathlib import Path
ROOT = Path.home() / "fow-sprint"
VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
version = int(sys.argv[1])
def balance(board, white):
    return sum(VALUE[c.lower()] * (1 if c.isupper() == white else -1) for c in board if c.isalpha())
rows = []
for path in sorted((ROOT / "data/ladder/games").glob("*.json")):
    g = json.loads(path.read_text())
    white = g["white"] == "Preface"
    if (g["whiteVersion"] if white else g["blackVersion"]) != version:
        continue
    frames = g["frames"]
    series = [balance(f["board"], white) for f in frames]
    first = None
    for t in range(len(series) - 4):
        if abs(series[t]) >= 3 and all(abs(x) >= 3 and (x > 0) == (series[t] > 0) for x in series[t:t + 4]):
            first = (t, series[t]); break
    points = {"1-0": 1.0, "0-1": 0.0}.get(g["result"], 0.5)
    points = points if white else 1 - points
    moves = [f.get("move") for f in frames[1:]]
    mine = moves[0::2] if white else moves[1::2]
    castle = "long" if (("e1c1" if white else "e8c8") in mine) else "short" if (("e1g1" if white else "e8g8") in mine) else "none"
    opp = g["black"] if white else g["white"]
    rows.append((g.get("createdAt", g.get("created", ""))[11:16], path.stem, "W" if white else "B", points, opp[:18], len(frames) - 1, first, series[max(0, len(series) - 8)], min(series), max(series), castle, g.get("reason")))
rows.sort()
for r in rows:
    if r[3] < 1:
        print(f"{r[0]} {r[1]} {r[2]} {r[3]} vs {r[4]:18s} plies {r[5]:3d} | first piece up: {'we' if r[6] and r[6][1] > 0 else 'they' if r[6] else 'nobody'} at ply {r[6][0] if r[6] else '-'} | balance 8 plies before end {r[7]:+d} (min {r[8]:+d}, max {r[9]:+d}) | castled {r[10]} | {r[11]}")
import collections
c = collections.defaultdict(lambda: [0, 0.0])
for r in rows:
    k = "we first" if r[6] and r[6][1] > 0 else "they first" if r[6] else "nobody"
    c[k][0] += 1; c[k][1] += r[3]
    c["castled " + r[10]][0] += 1; c["castled " + r[10]][1] += r[3]
    c["as " + r[2]][0] += 1; c["as " + r[2]][1] += r[3]
for k, (n, p) in sorted(c.items()):
    print(f"  {k:14s} {p:5.1f} / {n}")
