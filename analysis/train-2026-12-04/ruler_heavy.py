import json, sys
from pathlib import Path
import numpy as np
AROSE = ("king", "walk-in unseen", "walk-in seen", "left unseen", "left seen", "opened", "no capture")
def groups(folder, board):
    t = dict(np.load(folder))
    index = json.loads((Path(str(folder).replace("-forgiven.npz", "")) / "teams.json").read_text())
    players = json.loads(Path(board).read_text())["players"]
    size = max(index.values()) + 1
    name, rating = np.full(size, "", dtype=object), np.zeros(size)
    for p in players:
        if p["id"] in index:
            name[index[p["id"]]] = p["name"]; rating[index[p["id"]]] = float(p["rating"] or 0)
    return t, name, rating
def show(t, label, mask, moves):
    print(f"\n--- {label}: {moves} moves, {int(mask.sum())} errors in sight")
    for vlabel, low, high in (("queen", 9, 10), ("rook", 5, 6), ("knight/bishop", 3, 4), ("pawn", 1, 2)):
        v = mask & (t["victim"] >= low) & (t["victim"] < high)
        if v.sum() == 0: continue
        parts = []
        for a, alabel in enumerate(AROSE):
            for cap in (False, True):
                pick = v & (t["arose"] == a) & (t["capture"] == cap)
                if pick.sum():
                    parts.append(f"{alabel}{' by a capture' if cap else ''} {1000 * pick.sum() / moves:.2f}")
        ex = [f"{l} {1000 * (v & (t['exchange'] == e)).sum() / moves:.2f}" for e, l in enumerate(("cheaper", "equal", "dearer"))]
        print(f"  {vlabel:14s} {1000 * v.sum() / moves:5.2f} /1000, size {100 * t['fresh'][v].mean():4.1f}%, back {t['back'][v].sum() / t['fresh'][v].sum():4.0%}, paid a move {100 * (t['fresh'][v] - t['back'][v]).sum() / moves:.3f}% | taker: {', '.join(ex)} | {'; '.join(parts)}")
    print(f"  all            paid a move {100 * (t['fresh'][mask] - t['back'][mask]).sum() / moves:.3f}%")
for folder in sys.argv[2:]:
    t, name, rating = groups(folder, sys.argv[1])
    who, mover = name[t["team"]], name[t["moves_team"]]
    lvl, mlvl = rating[t["team"]], rating[t["moves_team"]]
    print(f"\n===== {folder}")
    for team in ("Greek Gift", "duck", "Knight Vision", "Farsight", "Foggy Fischer"):
        if (mover == team).sum() >= 3000: show(t, team, who == team, int((mover == team).sum()))
    for label, low, high in (("2000+", 2000, 9999), ("1900-1999", 1900, 2000), ("1800-1899 (not us)", 1800, 1900), ("under 1800", 1, 1800)):
        m = int(((mlvl >= low) & (mlvl < high) & (mover != "Preface")).sum())
        if m >= 3000: show(t, label, (lvl >= low) & (lvl < high) & (who != "Preface"), m)
    for v in np.unique(t["moves_version"][mover == "Preface"]):
        m = int(((mover == "Preface") & (t["moves_version"] == v)).sum())
        if m >= 500: show(t, f"Preface v{int(v)}", (who == "Preface") & (t["version"] == v), m)
