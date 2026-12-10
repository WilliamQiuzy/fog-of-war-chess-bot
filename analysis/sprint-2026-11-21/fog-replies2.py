"""fog-replies.py, second look: when the attacked side moves the piece away, was it the piece it had just moved,
is the reply a capture, and how often does that side move the same piece twice running anyway?
    PYTHONPATH=. python fog-replies2.py ACTIVE.json
"""
import glob, json, sys
from collections import Counter
from pathlib import Path

import chess

from sprint.starter_rules import FowBoard, observation

WORTH = {chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}
rating = {k: v[1] for k, v in json.loads(Path(sys.argv[1]).read_text()).items()}
c = Counter()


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
        victim_side = f"{bucket} (attacked by us)" if white == we_white else f"we (attacked by {bucket})"
        mover_side = "we" if white == we_white else bucket
        mover = truth.piece_at(move.from_square)
        # baseline: does the side to move move the piece it moved on its previous turn (a N/B/R/Q)?
        if t >= 8 and mover is not None:
            previous = moves[t - 2]
            piece_there = truth.piece_at(previous.to_square)
            if piece_there is not None and piece_there.color == white and piece_there.piece_type in WORTH:
                c[(mover_side, "base", "last-moved piece on board")] += 1
                c[(mover_side, "base", "moved it again")] += move.from_square == previous.to_square
            n = sum(1 for sq, p in truth.piece_map().items() if p.color == white and p.piece_type in WORTH)
            c[(mover_side, "base", "pieces")] += n
            c[(mover_side, "base", "piece moves")] += mover.piece_type in WORTH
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
                reply = moves[t + 1]
                just_moved = t >= 1 and moves[t - 1].to_square == target
                away = reply.from_square == target
                c[(victim_side, "events")] += 1
                c[(victim_side, "target is the piece it had just moved")] += just_moved
                c[(victim_side, "just moved: moves away")] += just_moved and away
                c[(victim_side, "not just moved")] += not just_moved
                c[(victim_side, "not just moved: moves away")] += (not just_moved) and away
                if away:
                    c[(victim_side, "away by capturing")] += after.piece_at(reply.to_square) is not None
                    # is the square it goes to safe on the true board (not attacked by the attacker's side)?
                    later = after.copy(); later.push(reply)
                    c[(victim_side, "away to a square not attacked")] += not later.is_attacked_by(white, reply.to_square)
                # did the attacked side see the attacker's ORIGIN square before the move (so it saw the piece leave)?
                before_seen = seen(truth, not white)
                c[(victim_side, "saw the attacker before it moved")] += move.from_square in before_seen
                c[(victim_side, "saw it before: moves away")] += (move.from_square in before_seen) and away
                c[(victim_side, "did not see it before")] += move.from_square not in before_seen
                c[(victim_side, "did not see it before: moves away")] += (move.from_square not in before_seen) and away
                break
        truth.push(move)
sides = sorted({k[0] for k in c})
for side in sides:
    print("==", side)
    for k, v in sorted(c.items()):
        if k[0] == side:
            print("   ", " / ".join(k[1:]), v)
