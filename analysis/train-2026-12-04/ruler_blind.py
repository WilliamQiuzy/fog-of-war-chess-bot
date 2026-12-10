"""Blind captures by (capturing man, man taken): open and played, good ones and mines, for a few groups."""
import json, sys
from collections import defaultdict
from pathlib import Path
import chess
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from insight import STEPS, UNKNOWN, WORTH
from ruler_mines import position, ERROR, GOOD, PAWN
board_path, folder = Path(sys.argv[1]), Path(sys.argv[2])
players = json.loads(board_path.read_text())["players"]
index = json.loads((folder / "teams.json").read_text())
size = max(index.values()) + 1
name, rating = np.full(size + 1, "", dtype=object), np.zeros(size + 1)
for p in players:
    if p["id"] in index:
        name[index[p["id"]]] = p["name"]; rating[index[p["id"]]] = float(p["rating"] or 0)
acc = defaultdict(lambda: np.zeros(8))   # (group, man, victim) -> good open, good played, mine open, mine played, other open, other played, positions-with, -
moves = defaultdict(float)
worth = np.asarray([WORTH.get(c, 0) for c in range(13)])
def groups_of(team, version):
    out = []
    n = name[team]
    if n == "Preface": out.append(f"Preface v{version}")
    elif n == "Greek Gift": out.append("Greek Gift")
    r = rating[team]
    if n != "Preface":
        out.append("2000+" if r >= 2000 else "1900-1999" if r >= 1900 else "1800-1899" if r >= 1800 else "under 1800")
        if r >= 2000 and n != "Greek Gift": out.append("2000+ without Greek Gift")
    return out
for path in sorted(folder.glob("ds-*.npz")):
    with np.load(path) as d:
        flat, truth, ptr = d["legal_flat"].astype(np.int64), d["legal_truth"].astype(np.int64), d["legal_ptr"].astype(np.int64)
        hang = d["legal_hang"].astype(np.int64) * 4
        n = len(ptr) - 1
        owner = np.repeat(np.arange(n), np.diff(ptr))
        known = truth != UNKNOWN
        best = np.full(n, -1, dtype=np.int64); np.maximum.at(best, owner[known], truth[known])
        board, latest, danger = d["board"], d["obs"][:, -1, :], d["danger"]
        frm, to = flat // 64, flat % 64
        man, target = board[owner, frm], board[owner, to]
        loss = (best[owner] - truth) / STEPS
        played = flat == (d["move_from"].astype(np.int64) * 64 + d["move_to"].astype(np.int64))[owner]
        vw, mw = worth[np.clip(target - 6, 0, 12)], worth[man]
        cheaper = known & (target >= 7) & (vw < mw) & (man != 6)
        judged = np.zeros(n, dtype=bool); judged[owner[played & known]] = True; judged &= best >= 0
        unseen = np.zeros(len(flat), dtype=bool)
        need = cheaper & danger[owner, to]
        for i in np.unique(owner[need]):
            if not judged[i]: continue
            place, seen = position(board[i]), latest[i]
            for e in np.flatnonzero(need[ptr[i]:ptr[i + 1]]) + ptr[i]:
                unseen[e] = not any(8 <= seen[sq] <= 13 for sq in place.attackers(chess.BLACK, int(to[e])))
        blind = cheaper & (unseen | ~danger[owner, to]) & judged[owner]
        mine = blind & danger[owner, to] & (loss >= ERROR) & (hang >= PAWN)
        good = blind & (loss <= GOOD)
        team, version = d["team"], d["version"]
        for i in np.flatnonzero(judged):
            for g in groups_of(int(team[i]), int(version[i])): moves[g] += 1
        for e in np.flatnonzero(blind):
            i = owner[e]
            row = np.array([good[e], good[e] & played[e], mine[e], mine[e] & played[e], (~good[e]) & (~mine[e]), (~good[e]) & (~mine[e]) & played[e], 0, 0], dtype=float)
            for g in groups_of(int(team[i]), int(version[i])):
                acc[(g, int(mw[e]), int(vw[e]))] += row
                acc[(g, 0, 0)] += row
order = [g for g in ("Greek Gift", "2000+ without Greek Gift", "1900-1999", "1800-1899", "under 1800", "Preface v11", "Preface v12") if moves[g] > 0]
print(f"{folder.name}: blind captures a 1000 positions | good: open, share played | mines: open, share played, stepped on a 1000 moves")
for mw_, vw_, label in ((0, 0, "all"), (3, 1, "N/B takes P"), (5, 1, "R takes P"), (5, 3, "R takes N/B"), (9, 1, "Q takes P"), (9, 3, "Q takes N/B"), (9, 5, "Q takes R")):
    print(f"  {label}")
    for g in order:
        a, m = acc[(g, mw_, vw_)], moves[g]
        print(f"    {g:26s} good {1000*a[0]/m:6.1f} open, {100*a[1]/max(a[0],1):5.1f}% played | mines {1000*a[2]/m:6.1f} open, {100*a[3]/max(a[2],1):5.2f}% played -> {1000*a[3]/m:5.2f} a 1000 moves ({int(a[3])}) | ratio good:mine {a[1]/max(a[0],1)/max(a[3]/max(a[2],1),1e-9):6.0f}")
