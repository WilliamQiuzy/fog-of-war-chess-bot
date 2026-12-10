"""How often a ladder team leaves a piece where an attacker it cannot see can take it with profit.

In archived games: after a move by P, a piece of the opponent O (knight or better) is "stalked" if P
attacks it only with pieces O does not see and taking it wins material.  Counted by O's rating: how
often the piece is still there to be taken after O's reply, and how often P takes it.
    PYTHONPATH=. python stalk-rate.py GAMES
"""
import json, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess

HOME = Path.home()
VALUE = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 100}

def stalked(board, mover, view):
    """(value, square) of the best piece of the side to move that `mover` can take with profit, unseen."""
    best = None
    them = not mover
    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is None or piece.color != them or piece.piece_type in (chess.PAWN, chess.KING):
            continue
        attackers = list(board.attackers(mover, square))
        if not attackers or any(view[a] != "?" for a in attackers):
            continue
        cheapest = min(VALUE[board.piece_at(a).piece_type] for a in attackers)
        guarded = bool(board.attackers(them, square))
        gain = VALUE[piece.piece_type] - (cheapest if guarded else 0)
        if gain > 0 and (best is None or gain > best[0]):
            best = (gain, square)
    return best

def one_game(job):
    moves, white_rating, black_rating = job
    from sprint.starter_rules import FowBoard, observation
    board = FowBoard()
    out = []
    for t, uci in enumerate(moves[:-2]):
        mover = board.turn
        board.push(chess.Move.from_uci(uci))
        king = board.king(not mover)
        if king is None or board.is_attacked_by(mover, king) or board.is_attacked_by(not mover, board.king(mover) if board.king(mover) is not None else 0):
            continue
        threat = stalked(board, mover, observation(board, not mover))
        if threat is None:
            continue
        gain, square = threat
        reply, follow = chess.Move.from_uci(moves[t + 1]), chess.Move.from_uci(moves[t + 2])
        after = board.copy()
        after.push(reply)
        victim_stays = reply.from_square != square and after.piece_at(square) is not None and after.piece_at(square).color != mover
        still = False
        if victim_stays:
            attackers = list(after.attackers(mover, square))
            if attackers:
                cheapest = min(VALUE[after.piece_at(a).piece_type] for a in attackers)
                guarded = bool(after.attackers(not mover, square))
                still = VALUE[after.piece_at(square).piece_type] - (cheapest if guarded else 0) > 0
        taken = still and follow.to_square == square
        rating = black_rating if mover == chess.WHITE else white_rating   # the stalked side
        own = white_rating if mover == chess.WHITE else black_rating
        out.append((rating, own, gain, still, taken))
    return out

if __name__ == "__main__":
    from sprint.data.replay_store import _shard_paths, iter_shard_records
    games = int(sys.argv[1])
    board = json.loads((HOME / "fow/data/leaderboard-20261119T2223Z.json").read_text())
    rating = {p["id"]: p["rating"] for p in board["players"] if p.get("rating") is not None}
    jobs = []
    for shard in reversed(_shard_paths(HOME / "fow/data/replays", "compact")):
        for record in iter_shard_records(shard):
            w, b = rating.get(record.get("whitePlayerId")), rating.get(record.get("blackPlayerId"))
            if w is not None and b is not None and len(record["moves"]) >= 24:
                jobs.append((record["moves"], w, b))
        if len(jobs) >= games:
            break
    jobs = jobs[:games]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [row for game in pool.map(one_game, jobs, chunksize=16) for row in game]
    plies = sum(len(j[0]) for j in jobs)
    print(f"{len(jobs)} games, {plies} plies, {len(rows)} moves after which a piece was stalked ({1000 * len(rows) / plies:.0f} per 1000 plies)")
    for name, low, high in (("below 1600", 0, 1600), ("1600-1799", 1600, 1800), ("1800-1899", 1800, 1900), ("1900-1999", 1900, 2000), ("2000+", 2000, 9999)):
        g = [r for r in rows if low <= r[0] < high]
        if g:
            big = [r for r in g if r[2] >= 5]
            print(f"  stalked side rated {name:10s}: {len(g):6d} cases | still there to take after its reply {sum(r[3] for r in g) / len(g):5.1%} | taken {sum(r[4] for r in g) / len(g):5.1%}"
                  f" | rook or queen's worth: {len(big)} cases, still there {sum(r[3] for r in big) / max(1, len(big)):5.1%}, taken {sum(r[4] for r in big) / max(1, len(big)):5.1%}")
