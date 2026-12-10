"""Hidden attacks by team, across the games of teams rated 1850+ (capped per pairing): a quiet move at level
material that newly attacks an enemy knight, bishop, rook or queen it would win (the target is worth more than
the attacker, or nothing guards it) from a square the enemy does not see after the move.  For each team as
attacker and as defender: how often per 1000 level moves, how often the target is safe after the reply
(answered), and how often it is taken on the next move.
    PYTHONPATH=. python ambush.py [GAMES_PER_PAIRING]
One-off analysis code, not repository code."""
import random, sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import chess

from load import load, ratings

WORTH = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def lead(board):
    return sum(WORTH[p.piece_type] * (1 if p.color else -1) for p in board.piece_map().values())


def wins(board, attacker_square, target_square):
    """Would the piece on attacker_square win material by taking on target_square (it attacks it)?"""
    a, x = board.piece_at(attacker_square), board.piece_at(target_square)
    if a is None or x is None or a.color == x.color or x.piece_type in (chess.PAWN, chess.KING):
        return False
    if target_square not in board.attacks(attacker_square):
        return False
    return WORTH[a.piece_type] < WORTH[x.piece_type] or not board.attackers(x.color, target_square)


def scan(game):
    from sprint.starter_rules import FowBoard, observation
    board = FowBoard()
    out = Counter()
    pending = None   # (attacker colour, attacker square, target square) created by the last move
    moves = game["moves"]
    for t, uci in enumerate(moves):
        white = t % 2 == 0
        move = chess.Move.from_uci(uci)
        me, other = (game["white"], game["black"]) if white else (game["black"], game["white"])
        if pending is not None:
            colour, a_sq, x_sq, attacker, defender = pending
            # this is the attacker's next move: did it take the target?
            pending = None
        level = abs(lead(board)) <= 2
        quiet = board.piece_at(move.to_square) is None and not board.is_en_passant(move) and not board.is_castling(move)
        mover_piece = board.piece_at(move.from_square)
        before = set()
        if quiet and level and mover_piece is not None:
            before = {sq for sq in board.attacks(move.from_square) if wins(board, move.from_square, sq)}
        was_level = level
        board.push(move)
        if board.king(True) is None or board.king(False) is None:
            break
        if was_level:
            out[(me, "moves")] += 1
        if quiet and was_level and mover_piece is not None and t + 2 < len(moves):
            view = observation(board, not white)   # what the other side sees now
            hidden = view[move.to_square] == "?"
            targets = [sq for sq in board.attacks(move.to_square) if wins(board, move.to_square, sq) and sq not in before]
            if targets:
                target = max(targets, key=lambda sq: WORTH[board.piece_at(sq).piece_type])
                kind = "hidden" if hidden else "seen"
                reach = "long" if mover_piece.piece_type in (chess.BISHOP, chess.ROOK, chess.QUEEN) else "short"
                reply = chess.Move.from_uci(moves[t + 1])
                after = board.copy(); after.push(reply)
                gone = after.king(True) is None or after.king(False) is None
                attacker_alive = after.piece_at(move.to_square) is not None and after.piece_at(move.to_square).color == white
                still = (not gone) and attacker_alive and after.piece_at(target) is not None and after.piece_at(target).color != white and wins(after, move.to_square, target)
                taken = False
                if not gone:
                    nxt = chess.Move.from_uci(moves[t + 2])
                    victim = after.piece_at(nxt.to_square)
                    taken = victim is not None and victim.color != white and victim.piece_type in (chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN) and still and nxt.to_square == target
                for key in ((me, "made", kind, reach), (other, "faced", kind, reach)):
                    out[key] += 1
                    out[key + ("answered",)] += not still
                    out[key + ("taken",)] += taken
    return out


if __name__ == "__main__":
    cap = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    rating = ratings()
    per = defaultdict(list)
    for g in load():
        if rating.get(g["white"], 0) >= 1850 and rating.get(g["black"], 0) >= 1850 and g["createdAt"] >= "2026-11-08":
            per[(g["white"], g["black"])].append(g)
    rng = random.Random(2)
    games = []
    for pair, gs in sorted(per.items()):
        rng.shuffle(gs)
        games += gs[:cap]
    total = Counter()
    with Pool(2) as pool:
        for c in pool.imap_unordered(scan, games, chunksize=16):
            total.update(c)
    teams = sorted({k[0] for k in total}, key=lambda n: -rating.get(n, 0))
    print(f"{len(games)} games since 2026-11-08 between teams rated 1850+")
    for role in ("made", "faced"):
        print(f"-- hidden winning attacks {role}, per 1000 level moves | answered | taken next move (per 1000 level moves)")
        for team in teams:
            n = total[(team, "moves")]
            if n < 3000:
                continue
            cells = []
            for kind, reach in (("hidden", "short"), ("hidden", "long"), ("seen", "short"), ("seen", "long")):
                k = (team, role, kind, reach)
                made = total[k]
                cells.append(f"{kind} {reach} {1000 * made / n:5.1f} | {total[k + ('answered',)] / max(1, made):4.0%} | {1000 * total[k + ('taken',)] / n:4.1f}")
            print(f"   {team:22s} {rating.get(team, 0):5.0f} n={n:6d}  " + "   ".join(cells))
