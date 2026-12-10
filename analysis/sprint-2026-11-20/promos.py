"""Promotions in our ladder games of one version: who promoted, when, and the result."""
import json, sys
from pathlib import Path
version = int(sys.argv[1])
tot = {"we": [0, 0.0], "they": [0, 0.0], "both": [0, 0.0], "none": [0, 0.0]}
for path in sorted((Path.home() / "fow-sprint/data/ladder/games").glob("*.json")):
    g = json.loads(path.read_text())
    white = g["white"] == "Preface"
    if (g["whiteVersion"] if white else g["blackVersion"]) != version:
        continue
    frames = g["frames"]
    mine, theirs = [], []
    for t, f in enumerate(frames[1:], start=1):
        m = f["move"]
        if len(m) == 5:
            ((mine if (t % 2 == 1) == white else theirs)).append(t)
    points = {"1-0": 1.0, "0-1": 0.0}.get(g["result"], 0.5)
    points = points if white else 1 - points
    key = "both" if mine and theirs else "we" if mine else "they" if theirs else "none"
    tot[key][0] += 1; tot[key][1] += points
    if theirs and points < 1:
        print(f"  {path.stem} {'W' if white else 'B'} {points} plies {len(frames) - 1}: they promoted at {theirs}, we at {mine}")
for k, (n, p) in tot.items():
    print(f"{k:5s} promoted: {p} / {n}")
