"""Blind captures that MATTER: the capture is the best move and every move elsewhere is 0.10+ worse; and mines in undecided positions."""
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
acc = defaultdict(lambda: np.zeros(6))   # group -> decisive open, played, mines-undecided open, played, heavy decisive open, played
moves = defaultdict(float)
worth = np.asarray([WORTH.get(c, 0) for c in range(13)])
def groups_of(team, version):
    n, r = name[team], rating[team]
    if n == "Preface": return [f"Preface v{version}"]
    out = ["2000+" if r >= 2000 else "1900-1999" if r >= 1900 else "1800-1899" if r >= 1800 else "under 1800"]
    if n in ("Greek Gift", "Knight Vision", "duck", "Farsight", "Foggy Fischer"): out.append(n)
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
        undecided = (best >= 0.2 * STEPS) & (best <= 0.8 * STEPS)
        team, version = d["team"], d["version"]
        cand = cheaper & judged[owner] & ((loss <= GOOD) | (danger[owner, to] & (loss >= ERROR) & (hang >= PAWN)))
        for i in np.unique(owner[cand]):
            place, seen = None, latest[i]
            seg = np.arange(ptr[i], ptr[i + 1])
            gs = groups_of(int(team[i]), int(version[i]))
            for e in seg[cand[seg]]:
                unseen = False
                if danger[i, to[e]]:
                    place = place or position(board[i])
                    unseen = not any(8 <= seen[sq] <= 13 for sq in place.attackers(chess.BLACK, int(to[e])))
                    if not unseen: continue                      # a cover in view: not a blind capture
                if loss[e] <= GOOD:
                    other = seg[known[seg] & (to[seg] != to[e])]
                    margin = (truth[e] - truth[other].max()) / STEPS if len(other) else 1.0
                    if margin >= 0.10:
                        for g in gs:
                            acc[g] += (1, played[e], 0, 0, mw[e] >= 5, played[e] and mw[e] >= 5)
                elif unseen and undecided[i]:
                    for g in gs:
                        acc[g] += (0, 0, 1, played[e], 0, 0)
        for i in np.flatnonzero(judged):
            for g in groups_of(int(team[i]), int(version[i])): moves[g] += 1
order = [g for g in ("Greek Gift", "Farsight", "Knight Vision", "duck", "Foggy Fischer", "2000+", "1900-1999", "1800-1899", "under 1800", "Preface v11", "Preface v12") if moves[g] > 0]
print(f"{folder.name}: blind captures that matter (the capture is best and everything elsewhere is 0.10+ worse) | mines in undecided positions (best move 0.2-0.8)")
for g in order:
    a, m = acc[g], moves[g]
    lo = hi = 0
    if a[0]:
        p = a[1] / a[0]; se = (p * (1 - p) / a[0]) ** 0.5; lo, hi = p - 1.96 * se, p + 1.96 * se
    print(f"  {g:14s} must-take: {1000*a[0]/m:5.1f} open a 1000, played {100*a[1]/max(a[0],1):5.1f}% ({100*lo:4.1f}..{100*hi:4.1f}; {int(a[1])} of {int(a[0])}); by rook/queen {100*a[5]/max(a[4],1):5.1f}% of {int(a[4])}"
          f" | mines: {a[2]/m:5.2f} open a position, played {100*a[3]/max(a[2],1):5.2f}% -> {1000*a[3]/m:5.2f} a 1000 moves ({int(a[3])})")
