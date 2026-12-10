"""How does the side whose piece is newly attacked from the fog (a winning attack it cannot see) reply?
Our ladder games from version 7 on, both directions.
    PYTHONPATH=. python fog-replies.py ACTIVE.json
"""
import glob, json, sys
from collections import Counter, defaultdict
from pathlib import Path

import chess

from sprint.starter_rules import FowBoard, observation

WORTH = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
rating = {k: v[1] for k, v in json.loads(Path(sys.argv[1]).read_text()).items()}
reply_kind, pieces, then = defaultdict(Counter), defaultdict(Counter), defaultdict(Counter)
total, moves_seen = Counter(), Counter()


def seen(board, white):
    view = observation(board, white)
    return {sq for sq in range(64) if view[sq] != "?"}


for path in glob.glob(str(Path.home() / "fow-sprint/data/ladder/games/*.json")):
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
        group = f"we attack {bucket}" if white == we_white else f"{bucket} attacks us"
        moves_seen[group] += t >= 6
        mover = truth.piece_at(move.from_square)
        after = truth.copy()
        after.push(move)
        if t >= 6 and mover is not None and after.piece_at(move.to_square) is not None and t + 2 < len(moves) \
                and after.king(not white) is not None and move.to_square not in seen(after, not white):
            for target in after.attacks(move.to_square):
                piece = after.piece_at(target)
                if piece is None or piece.color == white or piece.piece_type not in WORTH:
                    continue
                if target in truth.attacks(move.from_square) and mover.piece_type != chess.PAWN:
                    continue
                if not (WORTH[piece.piece_type] > WORTH.get(mover.piece_type, 1) or not after.is_attacked_by(not white, target)):
                    continue
                reply, nxt = moves[t + 1], moves[t + 2]
                later = after.copy()
                victim = later.piece_at(reply.to_square)
                later.push(reply)
                king = later.king(white)
                check = king is not None and later.is_attacked_by(not white, king)
                if reply.from_square == target:
                    kind = "moves the piece away"
                elif victim is not None and reply.to_square == move.to_square:
                    kind = "takes the attacker"
                elif check:
                    kind = "gives check"
                elif victim is not None and victim.piece_type != chess.PAWN:
                    kind = "takes a piece elsewhere"
                elif later.piece_at(move.to_square) is not None and not (later.attacks(move.to_square) & chess.BB_SQUARES[target]):
                    kind = "blocks the line"
                elif later.is_attacked_by(not white, target) and not after.is_attacked_by(not white, target) and WORTH[piece.piece_type] <= WORTH.get(mover.piece_type, 1):
                    kind = "guards it"
                else:
                    kind = "something else"
                total[group] += 1
                reply_kind[group][kind] += 1
                pieces[group][f"{chess.piece_symbol(mover.piece_type)} on {chess.piece_symbol(piece.piece_type)}"] += 1
                if kind != "moves the piece away":
                    then[group][(kind, "taken" if nxt.to_square == target else "not taken")] += 1
                break
        truth.push(move)
for group in sorted(total):
    n = total[group]
    print(f"== {group}: {n} hidden winning attacks in {moves_seen[group]} moves ({1000 * n / moves_seen[group]:.1f} per 1000)")
    print("   reply: " + ", ".join(f"{k} {v} ({v / n:.0%})" for k, v in reply_kind[group].most_common()))
    print("   attacker on target: " + ", ".join(f"{k} {v}" for k, v in pieces[group].most_common(8)))
    print("   when it stayed: " + ", ".join(f"{k[0]} -> {k[1]} {v}" for k, v in sorted(then[group].items())))
