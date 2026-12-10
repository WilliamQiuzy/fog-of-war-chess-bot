"""decisive.py for the rules of rules.py, with the clean one-reply judge: at the move where the first piece went
in the games the opponent was first a piece up, does the rule pick another move, and does that move keep the
material?  Also, over all first-piece losses, how many the rule would have turned.
    PYTHONPATH=. python decisive2.py SEAT-OWN2.jsonl
One-off analysis script, not repository code.
"""
import collections, importlib.util, json, sys
from pathlib import Path

import chess

from sprint.search import pywrap
from sprint.starter_rules import FowBoard, fow_moves

ROOT = Path.home() / "fow-sprint"
spec = importlib.util.spec_from_file_location("fp", ROOT / "runs/analysis/sprint-2026-11-21/first-piece.py")
fp = importlib.util.module_from_spec(spec); spec.loader.exec_module(fp)
VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}
RULES = {
    "v9": lambda e, queen: 0.0,
    "gp 0.45": lambda e, queen: 0.45 * e[3],
    "ga 0.3": lambda e, queen: 0.3 * e[6],
    "ga 0.6": lambda e, queen: 0.6 * e[6],
    "queen: ga 2": lambda e, queen: 2.0 * e[6] * queen,
    "queen: ga 2, others ga 0.3": lambda e, queen: (2.0 * queen + 0.3 * (1 - queen)) * e[6],
}


def material(board, white):
    return sum(VALUE[p.piece_type] * (1 if p.color == white else -1) for p in board.piece_map().values())


def net(truth, uci):
    white = truth.turn
    after = truth.copy(); after.push(chess.Move.from_uci(uci))
    king = after.king(white)
    gained = material(after, white) - material(truth, white)
    if king is None or after.is_attacked_by(not white, king):
        return gained - 1000
    best = 0
    for reply in fow_moves(after):
        nxt = after.copy(); nxt.push(reply)
        their = nxt.king(not white)
        if their is None or nxt.is_attacked_by(white, their):
            continue
        got = material(nxt, not white) - material(after, not white)
        if got > best:
            best = max(best, got - pywrap.capture_gain(nxt.fen()))
    return gained - best


seat = {}
for line in open(sys.argv[1]):
    g = json.loads(line)
    seat[g["id"]] = {d["ply"]: d for d in g["decisions"]}
cases = []
for path in sorted((ROOT / "data/ladder/games").glob("*.json")):
    g = json.loads(path.read_text())
    white = g["white"] == "Preface"
    if (g["whiteVersion"] if white else g["blackVersion"]) != 9 or path.stem not in seat:
        continue
    try:
        r = fp.analyse(g, white)
    except Exception:  # noqa: BLE001
        r = None
    if r is not None and seat[path.stem].get(r["ply"] - 2) is not None:
        cases.append((path.stem, r, seat[path.stem][r["ply"] - 2]))
print(f"{len(cases)} games in which the opponent was first a piece up")
for name, term in RULES.items():
    out = collections.Counter()
    for game, r, d in cases:
        truth = FowBoard(d["fen"])
        table = d["table"]
        least = min(e[2] for e in table.values())
        allowed = {m: e for m, e in table.items() if e[2] <= least + 1e-9}
        def queen(u):
            p = truth.piece_at(chess.Move.from_uci(u).from_square)
            return float(p is not None and p.piece_type == chess.QUEEN)
        pick = max(allowed, key=lambda u: allowed[u][0] - term(allowed[u], queen(u)))
        played = net(truth, r["mine"])
        chosen = net(truth, pick)
        best = max(net(truth, u) for u in table)
        if best - played < 200:
            kind = "no move kept the material"
        elif pick == r["mine"]:
            kind = "the game's move again"
        elif chosen - played >= 200:
            kind = "another move that keeps the material"
        else:
            kind = "another move that loses it too"
        out[kind] += 1
    print(f"   {name:28s} " + ", ".join(f"{k} {v}" for k, v in sorted(out.items())))
