"""New winning attacks on a knight, bishop, rook or queen, hidden from the attacked side or in its view, by long
(B/R/Q) or short (P/N/K) attacker: how many per 1000 moves in each direction, how often the piece is moved away
and how often taken.  Also: how much of the squares from which a slider could attack its pieces a side sees.
    PYTHONPATH=. python fog-replies4.py ACTIVE.json
"""
import glob, json, sys
from collections import Counter
from pathlib import Path

import chess

from sprint.starter_rules import FowBoard, observation

WORTH = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
rating = {k: v[1] for k, v in json.loads(Path(sys.argv[1]).read_text()).items()}
c, n_moves = Counter(), Counter()


def seen(board, white):
    view = observation(board, white)
    return {sq for sq in range(64) if view[sq] != "?"}


for path in sorted(glob.glob(str(Path.home() / "fow-sprint/data/ladder/games/*.json"))):
    d = json.loads(Path(path).read_text())
    we_white = d["white"] == "Preface"
    if ((d.get("whiteVersion") if we_white else d.get("blackVersion")) or 0) < 7:
        continue
    r = rating.get(d["black"] if we_white else d["white"], 1500.0)
    bucket = "1900+" if r >= 1900 else "1700-1899" if r >= 1700 else "<1700"
    moves = [chess.Move.from_uci(frame["move"]) for frame in d["frames"][1:]]
    truth = FowBoard()
    for t, move in enumerate(moves):
        white = t % 2 == 0
        who = f"we attack {bucket}" if white == we_white else f"{bucket} attacks us"
        mover = truth.piece_at(move.from_square)
        after = truth.copy()
        after.push(move)
        if t >= 6 and after.king(not white) is not None and t + 2 < len(moves):
            n_moves[who] += 1
            # exposure of the side NOT moving: its R/N/B/Q, and for each the empty squares on open queen lines to it;
            # how many of those squares does it see?
            view = seen(after, not white)
            lines = lines_seen = 0
            for sq, p in after.piece_map().items():
                if p.color == white or p.piece_type not in WORTH:
                    continue
                ray = chess.BB_RANK_ATTACKS[sq][chess.BB_RANK_MASKS[sq] & after.occupied] | chess.BB_FILE_ATTACKS[sq][chess.BB_FILE_MASKS[sq] & after.occupied] | chess.BB_DIAG_ATTACKS[sq][chess.BB_DIAG_MASKS[sq] & after.occupied]
                for s in chess.scan_forward(ray & ~after.occupied):
                    lines += 1
                    lines_seen += s in view
            c[(who, "line squares")] += lines
            c[(who, "line squares seen")] += lines_seen
            if mover is not None and after.piece_at(move.to_square) is not None:
                hidden = move.to_square not in view
                for target in after.attacks(move.to_square):
                    piece = after.piece_at(target)
                    if piece is None or piece.color == white or piece.piece_type not in WORTH:
                        continue
                    if target in truth.attacks(move.from_square) and mover.piece_type != chess.PAWN:
                        continue
                    if not (WORTH[piece.piece_type] > WORTH.get(mover.piece_type, 1) or not after.is_attacked_by(not white, target)):
                        continue
                    reply, nxt = moves[t + 1], moves[t + 2]
                    away = reply.from_square == target
                    key = (who, "long" if mover.piece_type in (chess.BISHOP, chess.ROOK, chess.QUEEN) else "short", "hidden" if hidden else "in view")
                    c[key + ("n",)] += 1
                    c[key + ("away",)] += away
                    c[key + ("taken",)] += (not away) and nxt.to_square == target
                    break
        truth.push(move)
for who in sorted(n_moves):
    m = n_moves[who]
    print(f"== {who}: {m} moves | of the empty squares on open lines to the attacked side's pieces it sees {c[(who, 'line squares seen')] / max(1, c[(who, 'line squares')]):.0%} ({c[(who, 'line squares')] / m:.1f} a position)")
    for reach in ("short", "long"):
        parts = []
        for vis in ("hidden", "in view"):
            n = c[(who, reach, vis, "n")]
            parts.append(f"{vis}: {1000 * n / m:4.1f} per 1000 ({n}), moved away {c[(who, reach, vis, 'away')] / max(1, n):.0%}, taken {c[(who, reach, vis, 'taken')]}")
        print(f"   {reach:5s} " + " | ".join(parts))
