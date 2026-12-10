"""Mines by what the mover could know of the hidden taker: remembered there, standing at home, or secret."""
import json, sys
from collections import defaultdict
from pathlib import Path
import chess
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from insight import STEPS, UNKNOWN, WORTH
from ruler_mines import position, ERROR, PAWN
board_path, folder = Path(sys.argv[1]), Path(sys.argv[2])
players = json.loads(board_path.read_text())["players"]
index = json.loads((folder / "teams.json").read_text())
size = max(index.values()) + 1
name, rating = np.full(size + 1, "", dtype=object), np.zeros(size + 1)
for p in players:
    if p["id"] in index:
        name[index[p["id"]]] = p["name"]; rating[index[p["id"]]] = float(p["rating"] or 0)
HOME = {**{sq: 1 for sq in range(48, 56)}, 56: 4, 63: 4, 57: 2, 62: 2, 58: 3, 61: 3, 59: 5, 60: 6}
STATUS = ("remembered there", "at home", "secret")
acc = defaultdict(lambda: np.zeros(4))   # (group, status, capture) -> open, stepped, size stepped, -
moves = defaultdict(float)
def groups_of(team, version):
    n, r = name[team], rating[team]
    if n == "Preface": return [f"Preface v{version}"]
    out = ["2000+" if r >= 2000 else "1900-1999" if r >= 1900 else "1800-1899" if r >= 1800 else "under 1800"]
    if n == "Greek Gift": out.append("Greek Gift")
    return out
for path in sorted(folder.glob("ds-*.npz")):
    with np.load(path) as d:
        flat, truth, ptr = d["legal_flat"].astype(np.int64), d["legal_truth"].astype(np.int64), d["legal_ptr"].astype(np.int64)
        hang = d["legal_hang"].astype(np.int64) * 4
        n = len(ptr) - 1
        owner = np.repeat(np.arange(n), np.diff(ptr))
        known = truth != UNKNOWN
        best = np.full(n, -1, dtype=np.int64); np.maximum.at(best, owner[known], truth[known])
        board, latest, danger, seen_type = d["board"], d["obs"][:, -1, :], d["danger"], d["seen_type"]
        frm, to = flat // 64, flat % 64
        man, target = board[owner, frm], board[owner, to]
        loss = (best[owner] - truth) / STEPS
        played = flat == (d["move_from"].astype(np.int64) * 64 + d["move_to"].astype(np.int64))[owner]
        judged = np.zeros(n, dtype=bool); judged[owner[played & known]] = True; judged &= best >= 0
        maybe = known & (man != 6) & danger[owner, to] & (loss >= ERROR) & (hang >= PAWN) & judged[owner]
        team, version = d["team"], d["version"]
        for i in np.flatnonzero(judged):
            for g in groups_of(int(team[i]), int(version[i])): moves[g] += 1
        for i in np.unique(owner[maybe]):
            place, seen, memory = position(board[i]), latest[i], seen_type[i]
            gs = groups_of(int(team[i]), int(version[i]))
            for e in np.flatnonzero(maybe[ptr[i]:ptr[i + 1]]) + ptr[i]:
                takers = list(place.attackers(chess.BLACK, int(to[e])))
                if any(8 <= seen[sq] <= 13 for sq in takers): continue
                status = 2
                for sq in takers:
                    kind = int(board[i][sq]) - 6
                    if memory[sq] == kind: status = min(status, 0)
                    elif HOME.get(sq) == kind: status = min(status, 1)
                cap = int(target[e] >= 7)
                for g in gs:
                    acc[(g, status, cap)] += (1, played[e], loss[e] * played[e], 0)
order = [g for g in ("Greek Gift", "2000+", "1900-1999", "1800-1899", "under 1800", "Preface v11", "Preface v12") if moves[g] > 0]
print(f"{folder.name}: mines by what the mover could know of the hidden taker | open a position, share played, stepped on a 1000 moves (events)")
for cap, clabel in ((1, "captures"), (0, "quiet moves")):
    print(f"  {clabel}")
    for g in order:
        cells = []
        for s, slabel in enumerate(STATUS):
            a, m = acc[(g, s, cap)], moves[g]
            cells.append(f"{slabel}: {a[0]/m:5.2f} open, {100*a[1]/max(a[0],1):5.2f}% -> {1000*a[1]/m:5.2f} ({int(a[1])})")
        print(f"    {g:14s} " + " | ".join(cells))
