"""v9's picks by the piece moved (seat-replay.py tables): what the belief said was at risk (gp) and what the
clean one-reply judge says was lost, with how often a piece and how often a queen's worth went.
    PYTHONPATH=. python by-piece.py SEAT.jsonl
One-off analysis script, not repository code.
"""
import collections, json, sys
from multiprocessing import Pool

import chess

VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}
NAMES = {1: "pawn", 2: "knight", 3: "bishop", 4: "rook", 5: "queen", 6: "king"}


def one(game):
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves

    def material(board, white):
        return sum(VALUE[p.piece_type] * (1 if p.color == white else -1) for p in board.piece_map().values())

    out = []
    for d in game["decisions"]:
        uci = d["chosen"]
        if uci not in d["table"] or abs(d["balance"]) > 2 or d["in_check"]:
            continue
        truth = FowBoard(d["fen"])
        white = truth.turn
        move = chess.Move.from_uci(uci)
        piece = truth.piece_at(move.from_square).piece_type
        capture = truth.piece_at(move.to_square) is not None
        after = truth.copy(); after.push(move)
        king = after.king(white)
        gained = material(after, white) - material(truth, white)
        if king is None or after.is_attacked_by(not white, king):
            net = gained - 1000
        else:
            best = 0
            for reply in fow_moves(after):
                nxt = after.copy(); nxt.push(reply)
                their = nxt.king(not white)
                if their is None or nxt.is_attacked_by(white, their):
                    continue
                got = material(nxt, not white) - material(after, not white)
                if got > best:
                    best = max(best, got - pywrap.capture_gain(nxt.fen()))
            net = gained - best
        forward = (chess.square_rank(move.to_square) - chess.square_rank(move.from_square)) * (1 if white else -1)
        far = (chess.square_rank(move.to_square) if white else 7 - chess.square_rank(move.to_square)) >= 4
        out.append((NAMES[piece] + (" capture" if capture else " quiet") + (", far half" if far and piece != 1 else ""), 1000 * d["table"][uci][3], net))
    return out


if __name__ == "__main__":
    games = [json.loads(line) for line in open(sys.argv[1])]
    with Pool(3) as pool:
        rows = [r for g in pool.map(one, games, chunksize=2) for r in g]
    groups = collections.defaultdict(list)
    for kind, said, net in rows:
        groups[kind].append((said, net))
        groups["all picks"].append((said, net))
    print(f"== {games[0]['team']}: {len(rows)} picks at level material")
    for kind, values in sorted(groups.items(), key=lambda kv: -len(kv[1])):
        n = len(values)
        said = sum(v[0] for v in values) / n
        lost = sum(max(0, -v[1]) for v in values) / n
        print(f"   {kind:28s} {n:5d} picks | belief said {said:6.1f} cp at risk | lost by the clean judge {lost:6.1f} cp | piece left {1000 * sum(v[1] <= -300 for v in values) / n:5.1f}, queen's worth {1000 * sum(v[1] <= -800 for v in values) / n:5.1f} per 1000")
