"""Hidden winning attacks: how often is one available to the side to move, and how often does it play one?
Our ladder games from version 7 on, both directions, short (P/N/K) and long (B/R/Q) attackers; and whether the
mover sees its target before the move.
    PYTHONPATH=. python uptake.py ACTIVE.json
"""
import glob, json, sys
from collections import Counter
from pathlib import Path

import chess

from sprint.starter_rules import FowBoard, fow_moves, observation

WORTH = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
rating = {k: v[1] for k, v in json.loads(Path(sys.argv[1]).read_text()).items()}
c = Counter()
TYPES = {}
kinds = Counter()
pieces = Counter()


def hidden_attacks(board, white):
    """{move: (reach, target)} for the side to move (white flag = the mover's colour)."""
    out = {}
    for move in fow_moves(board):
        mover = board.piece_at(move.from_square)
        if mover is None or board.piece_at(move.to_square) is not None:
            continue
        after = board.copy()
        after.push(move)
        if after.king(not white) is None or after.piece_at(move.to_square) is None:
            continue
        if observation(after, not white)[move.to_square] != "?":
            continue
        for target in after.attacks(move.to_square):
            piece = after.piece_at(target)
            if piece is None or piece.color == white or piece.piece_type not in WORTH:
                continue
            if target in board.attacks(move.from_square) and mover.piece_type != chess.PAWN:
                continue
            if WORTH[piece.piece_type] > WORTH.get(mover.piece_type, 1) or not after.is_attacked_by(not white, target):
                TYPES[(white, chess.piece_symbol(mover.piece_type) + " on " + chess.piece_symbol(piece.piece_type) + (" unguarded" if not after.is_attacked_by(not white, target) else " guarded"))] = 1
                out[move] = ("long" if mover.piece_type in (chess.BISHOP, chess.ROOK, chess.QUEEN) else "short", target)
                break
    return out


for path in sorted(glob.glob(str(Path.home() / "fow-sprint/data/ladder/games/*.json"))):
    d = json.loads(Path(path).read_text())
    we_white = d["white"] == "Preface"
    if ((d.get("whiteVersion") if we_white else d.get("blackVersion")) or 0) < 7:
        continue
    r = rating.get(d["black"] if we_white else d["white"], 1500.0)
    bucket = "1900+" if r >= 1900 else "1700-1899" if r >= 1700 else "<1700"
    truth = FowBoard()
    for t, frame in enumerate(d["frames"][1:]):
        move = chess.Move.from_uci(frame["move"])
        white = t % 2 == 0
        who = f"we against {bucket}" if white == we_white else f"{bucket} against us"
        balance = sum((WORTH.get(p.piece_type, 1 if p.piece_type == chess.PAWN else 0)) * (1 if p.color else -1) for p in truth.piece_map().values())
        if t >= 6 and truth.king(True) is not None and truth.king(False) is not None and abs(balance) <= 1:
            TYPES.clear()
            options = hidden_attacks(truth, white)
            for (side, kind) in TYPES:
                kinds[(who, kind)] += 1
            for p in truth.piece_map().values():
                pieces[(who, ("own " if p.color == white else "their ") + chess.piece_symbol(p.piece_type))] += 1
            view = observation(truth, white)
            c[(who, "moves")] += 1
            for reach in ("short", "long"):
                some = [m for m, (kind, _) in options.items() if kind == reach]
                seen_target = [m for m in some if view[options[m][1]] != "?"]
                c[(who, reach, "available")] += bool(some)
                c[(who, reach, "played")] += move in some
                c[(who, reach, "available, target in view")] += bool(seen_target)
                c[(who, reach, "played, target in view")] += move in seen_target
                c[(who, reach, "available, target unseen only")] += bool(some) and not seen_target
                c[(who, reach, "played, target unseen")] += move in some and move not in seen_target
        truth.push(move)
for who in sorted({k[0] for k in c}):
    m = c[(who, "moves")]
    print(f"== {who}: {m} moves")
    for reach in ("short", "long"):
        a, p = c[(who, reach, "available")], c[(who, reach, "played")]
        av, pv = c[(who, reach, "available, target in view")], c[(who, reach, "played, target in view")]
        au, pu = c[(who, reach, "available, target unseen only")], c[(who, reach, "played, target unseen")]
        print(f"   {reach:5s} available in {a / m:.1%} of positions, played {p} = {p / max(1, a):.0%} of those | target in view: available {av / m:.1%}, played {pv} ({pv / max(1, av):.0%}) | target never in view: available {au / m:.1%}, played {pu} ({pu / max(1, au):.0%})")

for who in sorted({k[0] for k in kinds}):
    if "1900" not in who: continue
    m = c[(who, "moves")]
    print("==", who, "| per 1000 positions:", ", ".join(f"{k[1]} {1000 * v / m:.0f}" for k, v in sorted(kinds.items(), key=lambda kv: -kv[1]) if k[0] == who and 1000 * v / m >= 4))
    print("   pieces a position:", ", ".join(f"{k[1]} {v / m:.2f}" for k, v in sorted(pieces.items()) if k[0] == who))
