"""fog-replies.py, third look: split hidden winning attacks by what the attacked side could know — the attacker
captured on its square (the loss is observed), it was in view before it moved, it was seen within the last
four of its own moves, or not at all — and by long (B/R/Q) or short (P/N/K) attacker.
    PYTHONPATH=. python fog-replies3.py ACTIVE.json [list]
"""
import glob, json, sys
from collections import Counter
from pathlib import Path

import chess

from sprint.starter_rules import FowBoard, observation

WORTH = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
rating = {k: v[1] for k, v in json.loads(Path(sys.argv[1]).read_text()).items()}
c = Counter()
listing = []


def seen(board, white):
    view = observation(board, white)
    return {sq for sq in range(64) if view[sq] != "?"}


for path in sorted(glob.glob(str(Path.home() / "fow-sprint/data/ladder/games/*.json"))):
    d = json.loads(Path(path).read_text())
    we_white = d["white"] == "Preface"
    if ((d.get("whiteVersion") if we_white else d.get("blackVersion")) or 0) < 7:
        continue
    opponent = d["black"] if we_white else d["white"]
    r = rating.get(opponent, 1500.0)
    bucket = "1900+" if r >= 1900 else "1700-1899" if r >= 1700 else "<1700"
    moves = [chess.Move.from_uci(frame["move"]) for frame in d["frames"][1:]]
    truth = FowBoard()
    # last_seen[side][square]: the ply at which side last saw the enemy piece now standing on square (follows the piece)
    last_seen = {True: {}, False: {}}
    for t, move in enumerate(moves):
        white = t % 2 == 0
        for side in (True, False):
            for sq in seen(truth, side):
                p = truth.piece_at(sq)
                if p is not None and p.color != side:
                    last_seen[side][sq] = t
        victim_side = f"{bucket} attacked by us" if white == we_white else f"we attacked by {bucket}"
        mover = truth.piece_at(move.from_square)
        captured = truth.piece_at(move.to_square) is not None or truth.is_en_passant(move)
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
                away = reply.from_square == target
                taken = (not away) and nxt.to_square == target
                seen_at = last_seen[not white].get(move.from_square)
                know = "it captured there" if captured else "in view before it moved" if seen_at == t else \
                    "seen within 4 moves" if seen_at is not None and t - seen_at <= 8 else "not seen lately"
                reach = "long" if mover.piece_type in (chess.BISHOP, chess.ROOK, chess.QUEEN) else "short"
                for key in ((victim_side, know, "all"), (victim_side, know, reach), (victim_side, "ALL", reach), (victim_side, "ALL", "all")):
                    c[key + ("n",)] += 1
                    c[key + ("away",)] += away
                    c[key + ("taken",)] += taken
                listing.append((victim_side, know, reach, d["id"], t, chess.piece_symbol(mover.piece_type) + move.uci(), chess.piece_symbol(piece.piece_type) + chess.square_name(target), reply.uci(), "away" if away else "TAKEN" if taken else "stays", opponent))
                break
        victim = truth.piece_at(move.to_square)
        truth.push(move)
        for side in (True, False):   # the record follows the moved piece; a captured piece's record goes
            book = last_seen[side]
            if move.from_square in book:
                value = book.pop(move.from_square)
                if side != white:
                    book[move.to_square] = value
            if side == white:
                book.pop(move.to_square, None)
for who in sorted({k[0] for k in c}):
    print("==", who)
    for know in ("ALL", "it captured there", "in view before it moved", "seen within 4 moves", "not seen lately"):
        parts = []
        for reach in ("all", "short", "long"):
            n = c[(who, know, reach, "n")]
            if n:
                parts.append(f"{reach}: {n} events, moved away {c[(who, know, reach, 'away')]} ({c[(who, know, reach, 'away')] / n:.0%}), taken {c[(who, know, reach, 'taken')]}")
        print(f"   {know:24s} " + " | ".join(parts))
if len(sys.argv) > 2:
    for row in listing:
        if "1900+" in row[0] and row[1] in ("seen within 4 moves", "not seen lately"):
            print(*row)
