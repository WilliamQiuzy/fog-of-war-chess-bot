"""The walk-ins among the large regrets of a regret.py file, one by one: what moved, how far up the board, what
would take it and since when that man had been out of the mover's sight.
    PYTHONPATH=. python walkins.py REGRET.jsonl SOURCE        SOURCE: own, or an extract.py file
One-off analysis code."""
import glob, json, sys
from collections import Counter
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
NAME = {1: "pawn", 2: "knight", 3: "bishop", 4: "rook", 5: "queen", 6: "king"}


def scan(game, moves):
    from sprint.starter_rules import FowBoard, fow_moves, observation
    import induce
    wanted = {r[0]: r for r in game["rows"] if abs(r[2]) <= 2 and r[3] >= 0.3 and r[5] == 1}
    out = []
    if not wanted:
        return out
    board = FowBoard()
    know = induce.Knowledge.start(board)
    for t, uci in enumerate(moves):
        if board.king(True) is None or board.king(False) is None:
            break
        move = chess.Move.from_uci(uci)
        if t in wanted:
            white = board.turn
            view = observation(board, white)
            after = board.copy(stack=False); after.push(move)
            loss, lost_sq, taker_sq = induce.threat(after, not white)
            if taker_sq is not None:
                rank = chess.square_rank(move.to_square) if white else 7 - chess.square_rank(move.to_square)
                taker = after.piece_at(taker_sq)
                trank = chess.square_rank(taker_sq) if white else 7 - chess.square_rank(taker_sq)
                since = t - know.since.get(taker_sq, -1) if know.since.get(taker_sq, -1) >= 0 else 99
                out.append({"team": bool(wanted[t][1]), "ply": t, "piece": NAME[board.piece_at(move.from_square).piece_type], "rank": rank,
                            "capture": board.piece_at(move.to_square) is not None, "taker": NAME[taker.piece_type], "taker_rank": trank,
                            "status": know.status(taker_sq, view), "since": since, "loss": min(loss, 9),
                            "distance": chess.square_distance(taker_sq, move.to_square)})
        after = board.copy(stack=False); after.push(move)
        if after.king(True) is None or after.king(False) is None:
            break
        know = know.push(board, move, after, t, {True: observation(after, True), False: observation(after, False)})
        board = after
    return out


if __name__ == "__main__":
    games = [json.loads(line) for line in open(sys.argv[1])]
    moves = {}
    if sys.argv[2] == "own":
        for path in glob.glob(str(ROOT / "data/ladder/games/*.json")):
            g = json.load(open(path))
            moves[g["id"]] = [f["move"] for f in g["frames"][1:]]
    else:
        for line in open(sys.argv[2]):
            g = json.loads(line)
            moves[g["id"]] = g["moves"]
    found = [x for g in games if g["id"] in moves for x in scan(g, moves[g["id"]])]
    n = {True: sum(1 for g in games for r in g["rows"] if r[1] and abs(r[2]) <= 2), False: sum(1 for g in games for r in g["rows"] if not r[1] and abs(r[2]) <= 2)}
    for who in (True, False):
        xs = [x for x in found if x["team"] == who]
        if not xs:
            continue
        k = len(xs)
        print(f"{'the team' if who else 'its opponents'}: {k} walk-ins costing 0.3+ ({1000 * k / n[who]:.1f} per 1000 level decisions); mean loss {sum(x['loss'] for x in xs) / k:.1f} points; median ply {sorted(x['ply'] for x in xs)[k // 2]}")
        print("   what moved: " + ", ".join(f"{a} {b / k:.0%}" for a, b in Counter(x["piece"] for x in xs).most_common()))
        print("   onto rank (mover's side, 0 = its back rank): " + ", ".join(f"{a}: {b / k:.0%}" for a, b in sorted(Counter(x["rank"] for x in xs).items())) + f"; captures {sum(x['capture'] for x in xs) / k:.0%}")
        print("   taken by: " + ", ".join(f"{a} {b / k:.0%}" for a, b in Counter(x["taker"] for x in xs).most_common()) + f"; taker next to the square {sum(x['distance'] <= 1 for x in xs) / k:.0%}, a knight's jump or further {sum(x['distance'] >= 2 for x in xs) / k:.0%}")
        print("   taker stood (mover's ranks): " + ", ".join(f"{a}: {b / k:.0%}" for a, b in sorted(Counter(x["taker_rank"] for x in xs).items())))
        st = Counter(x["status"] for x in xs)
        print(f"   taker: in view {st[0] / k:.0%}, remembered {st[1] / k:.0%}, at home {st[2] / k:.0%}, secret {st[3] / k:.0%}; secret ones last moved (plies ago): " + ", ".join(f"{a}: {b}" for a, b in sorted(Counter(min(x['since'], 12) for x in xs if x['status'] == 3).items())))
