"""What a side knows of the other's men, and what it does about it.  Through each game between teams rated
1850+, every man is "known" to the opponent if the opponent has had it in view on its present square since it
last moved (or it has just captured there, or it has never moved); otherwise "secret".
  walk-ins: for every legal move of the side to move, at level material: does it put the moved man where the
     other side wins two points or more by taking it (cheapest attacker, one recapture counted)?  How often is
     such a move played when the man that would take is secret, and when it is known?
  kings: how often does a move give a quiet check from a square the checked side does not see, when the mover
     knows where that king is and when it does not; and how often a king steps onto an attacked square.
    PYTHONPATH=. python secrecy.py [GAMES_PER_PAIRING]
One-off analysis code, not repository code."""
import random, sys
from collections import Counter, defaultdict
from multiprocessing import Pool

import chess

from load import load, ratings

WORTH = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def scan(game):
    from sprint.starter_rules import FowBoard, fow_moves, observation
    board = FowBoard()
    known = {sq: True for sq in board.piece_map()}   # square of a man -> does the other side know it stands there
    out = Counter()
    for t, uci in enumerate(game["moves"]):
        white = t % 2 == 0
        move = chess.Move.from_uci(uci)
        if board.king(True) is None or board.king(False) is None:
            break
        lead = sum(WORTH[p.piece_type] * (1 if p.color else -1) for p in board.piece_map().values())
        level = abs(lead) <= 2
        their_king = board.king(not white)
        king_known = known.get(their_king, False)
        if level:
            mp = board.piece_at(move.from_square)
            if mp is not None and mp.piece_type != chess.KING:
                rank = chess.square_rank(move.to_square) if white else 7 - chess.square_rank(move.to_square)
                out[("move zone", game["white"] if white else game["black"], "far" if rank >= 4 else "home")] += 1
            out["decisions"] += 1
            out[(game["black"] if white else game["white"], "decisions")] += 1
            out[(game["black"] if white else game["white"], "secret men")] += sum(1 for sq, p in board.piece_map().items() if p.color != white and not known.get(sq, False))
            out[(game["black"] if white else game["white"], "men")] += sum(1 for sq, p in board.piece_map().items() if p.color != white)
            for candidate in fow_moves(board):
                mover = board.piece_at(candidate.from_square)
                if mover is None:
                    continue
                victim = board.piece_at(candidate.to_square)
                gain = WORTH[victim.piece_type] if victim else 0
                after = board.copy(stack=False)
                after.push(candidate)
                to = candidate.to_square
                takers = [sq for sq in after.attackers(not white, to)]
                if not takers:
                    continue
                if mover.piece_type == chess.KING:
                    kind = "king step"
                    secret = not any(known.get(sq, False) for sq in takers)
                else:
                    guarded = bool(after.attackers(white, to))
                    takers = [sq for sq in takers if not (guarded and after.piece_at(sq).piece_type == chess.KING)]
                    if not takers:
                        continue
                    cheapest = min(takers, key=lambda sq: WORTH[after.piece_at(sq).piece_type])
                    loss = WORTH[mover.piece_type] - (WORTH[after.piece_at(cheapest).piece_type] if guarded else 0)
                    if loss - gain < 2:
                        continue
                    kind = "walk-in"
                    secret = not known.get(cheapest, False)
                key = (kind, "secret" if secret else "known")
                if candidate == move and kind == "walk-in":
                    rank = chess.square_rank(to) if white else 7 - chess.square_rank(to)
                    out[("walk-in zone", game["white"] if white else game["black"], "far" if rank >= 4 else "home")] += 1
                out[key + ("open",)] += 1
                out[key + ("played",)] += candidate == move
                setter = game["black"] if white else game["white"]
                out[(setter,) + key + ("open",)] += 1
                out[(setter,) + key + ("played",)] += candidate == move
        # play the move and update what each side knows
        capture = board.piece_at(move.to_square) is not None or board.is_en_passant(move)
        castling = board.is_castling(move)
        board.push(move)
        if board.king(True) is None or board.king(False) is None:
            break
        fresh = {}
        views = {True: observation(board, True), False: observation(board, False)}
        for sq, p in board.piece_map().items():
            seen = views[not p.color][sq] != "?"
            if sq == move.to_square and p.color == white:
                fresh[sq] = seen or capture
            elif castling and p.color == white and p.piece_type == chess.ROOK and sq not in known:
                fresh[sq] = seen
            else:
                fresh[sq] = known.get(sq, False) or seen
        known = fresh
        # a quiet check from a square the checked side does not see
        if their_king is not None and board.king(not white) is not None:
            k = board.king(not white)
            checkers = board.attackers(white, k)
            out[("moves", "king known" if king_known else "king secret")] += 1
            if checkers and not capture and all(views[not white][sq] == "?" for sq in checkers):
                out[("hidden check", "king known" if king_known else "king secret")] += 1
    return out


if __name__ == "__main__":
    cap = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    rating = ratings()
    per = defaultdict(list)
    for g in load():
        if rating.get(g["white"], 0) >= 1850 and rating.get(g["black"], 0) >= 1850 and g["createdAt"] >= "2026-11-08":
            per[(g["white"], g["black"])].append(g)
    rng = random.Random(4)
    games = []
    for pair, gs in sorted(per.items()):
        rng.shuffle(gs)
        games += gs[:cap]
    if len(sys.argv) > 2 and sys.argv[2] == "own":
        import glob, json, os
        games = []
        for path in glob.glob(os.path.expanduser("~/fow-sprint/data/ladder/games/*.json")):
            d = json.load(open(path))
            we_white = d["white"] == "Preface"
            if (d["whiteVersion"] if we_white else d["blackVersion"]) != 9 or rating.get(d["black"] if we_white else d["white"], 0) < 1850:
                continue
            games.append({"white": d["white"] if we_white else "strong teams against us", "black": d["black"] if not we_white else "strong teams against us", "moves": [f["move"] for f in d["frames"][1:]]})
        rating = dict(rating); rating["strong teams against us"] = 1.0; rating["Preface"] = 2.0
    total = Counter()
    with Pool(3) as pool:
        for c in pool.imap_unordered(scan, games, chunksize=8):
            total.update(c)
    n = total["decisions"]
    print(f"{len(games)} games between teams rated 1850+, {n} decisions at level material")
    for kind in ("walk-in", "king step"):
        for status in ("secret", "known"):
            o, p = total[(kind, status, "open")], total[(kind, status, "played")]
            print(f"   {kind:9s} where the taker is {status:6s}: {o / n:5.2f} such moves open per decision; played {p} times = {1000 * p / n:5.1f} per 1000 decisions; {100 * p / max(1, o):.2f}% of those open")
    print("   by the team whose men would take (its opponents are to move): secret men | losing moves open to the opponent, taker secret / known | played per 1000 opponent decisions, taker secret / known")
    for team in sorted({k[0] for k in total if isinstance(k, tuple) and len(k) == 2 and k[1] == "decisions"}, key=lambda x: -rating.get(x, 0)):
        d = total[(team, "decisions")]
        if d < 1500:
            continue
        print(f"      {team:22s} {rating.get(team, 0):5.0f} n={d:6d}  secret {total[(team, 'secret men')] / max(1, total[(team, 'men')]):4.0%} of its men | open {total[(team, 'walk-in', 'secret', 'open')] / d:4.2f} / {total[(team, 'walk-in', 'known', 'open')] / d:4.2f} | played {1000 * total[(team, 'walk-in', 'secret', 'played')] / d:5.1f} / {1000 * total[(team, 'walk-in', 'known', 'played')] / d:4.1f}")
    print("   by the team that moves: share of its moves that land in the far half | walk-ins per 1000 moves landing at home / in the far half")
    for team in sorted({k[1] for k in total if isinstance(k, tuple) and k[0] == "move zone"}, key=lambda x: -rating.get(x, 0)):
        mh, mf = total[("move zone", team, "home")], total[("move zone", team, "far")]
        wh, wf = total[("walk-in zone", team, "home")], total[("walk-in zone", team, "far")]
        if mh + mf < 1500:
            continue
        print(f"      {team:24s} far-half share {mf / (mh + mf):4.0%} | walk-ins per 1000: home {1000 * wh / max(1, mh):5.1f}, far half {1000 * wf / max(1, mf):5.1f} | all {1000 * (wh + wf) / (mh + mf):5.1f}")
    for status in ("king known", "king secret"):
        m, h = total[("moves", status)], total[("hidden check", status)]
        print(f"   mover has the other {status:11s}: {m} moves ({m / max(1, total[('moves', 'king known')] + total[('moves', 'king secret')]):.0%}); quiet checks from the fog {1000 * h / max(1, m):5.1f} per 1000 moves")
