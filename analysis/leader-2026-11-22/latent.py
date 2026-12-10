"""What a move leaves to be won if the opponent replies as ladder teams do (the learned opponent model on the
true position) instead of as well as possible: for the team's move and for v9's choice where they differ
(seat-replay.py output, level material, not in check), the model-weighted chance that our next move can win
300 cp or more, the expected centipawns, and the chance their reply leaves their king to be taken.
    PYTHONPATH=. python latent.py SEAT.jsonl [MAX_DECISIONS]
One-off analysis script, not repository code.
"""
import json, math, random, sys
from multiprocessing import Pool
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
VALUE = {chess.PAWN: 100, chess.KNIGHT: 320, chess.BISHOP: 330, chess.ROOK: 500, chess.QUEEN: 950, chess.KING: 0}
NET = None


def one(job):
    global NET
    fen, played, chosen = job
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves
    if NET is None:
        NET = pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin"))

    def material(board, white):
        return sum(VALUE[p.piece_type] * (1 if p.color == white else -1) for p in board.piece_map().values())

    def my_gain(board, white):
        """The most a single move of `white` (to move) nets: what it gains less what the capture search gives back."""
        best = 0
        for move in fow_moves(board):
            after = board.copy(); after.push(move)
            king = after.king(white)
            if king is None or after.is_attacked_by(not white, king):
                continue
            gained = material(after, white) - material(board, white)
            if gained <= best:
                continue
            best = max(best, gained - pywrap.capture_gain(after.fen()))
        return best

    truth = FowBoard(fen)
    white = truth.turn
    out = []
    for uci in (played, chosen):
        after = truth.copy(); after.push(chess.Move.from_uci(uci))
        king = after.king(white)
        if king is None or after.is_attacked_by(not white, king) or after.king(not white) is None:
            return None
        replies = list(fow_moves(after))
        if not replies:
            return None
        flip = 0 if after.turn else 56
        scores = pywrap.opp_scores(after.fen(), NET, [(m.from_square ^ flip) * 64 + (m.to_square ^ flip) for m in replies])
        top = max(scores)
        weights = [math.exp(s - top) for s in scores]
        total = sum(weights)
        chance = expected = king_chance = 0.0
        worst = 10000
        for reply, w in zip(replies, weights):
            p = w / total
            nxt = after.copy(); nxt.push(reply)
            their = nxt.king(not white)
            if their is None or nxt.is_attacked_by(white, their):
                king_chance += p
                continue
            gain = my_gain(nxt, white)
            worst = min(worst, gain)
            chance += p * (gain >= 300)
            expected += p * min(gain, 1000)
        out.append((chance, expected, king_chance, worst if worst < 10000 else 0))
    return out


if __name__ == "__main__":
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 800
    jobs = []
    for line in open(sys.argv[1]):
        g = json.loads(line)
        for d in g["decisions"]:
            if abs(d["balance"]) <= 2 and not d["in_check"] and d["played"] != d["chosen"]:
                jobs.append((d["fen"], d["played"], d["chosen"]))
    random.Random(5).shuffle(jobs)
    jobs = jobs[:limit]
    with Pool(3) as pool:
        rows = [r for r in pool.map(one, jobs, chunksize=8) if r is not None]
    n = len(rows)
    team = [r[0] for r in rows]; v9 = [r[1] for r in rows]
    names = ("chance our next move wins 300+", "expected centipawns to be won", "chance their reply leaves their king", "what the best reply still leaves (cp)")
    print(f"{n} decisions where the two differ")
    for k, name in enumerate(names):
        a = sum(x[k] for x in team) / n; b = sum(x[k] for x in v9) / n
        diff = [x[k] - y[k] for x, y in zip(team, v9)]
        mean = sum(diff) / n
        error = math.sqrt(sum((x - mean) ** 2 for x in diff) / n / n)
        print(f"   {name:42s} team's move {a:8.4f}   v9's choice {b:8.4f}   difference {mean:+.4f} +- {error:.4f}")
