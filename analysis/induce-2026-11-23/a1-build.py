"""Fitting data for the induced-error model: every decision of games between teams rated 1850+, with each
legal reply's opponent-network score, its cost on the true board, and what the mover knew of the man that
would take (induce.py).  Output: build-CAP.npz with
   games     team names and ids per game
   decisions one row per decision: game, ply, lead of the mover (points), first reply row, replies, played
   rows      one row per legal reply: the columns of induce.COLUMNS
    PYTHONPATH=. python a1-build.py [GAMES_PER_PAIRING] [SINCE]
One-off analysis code, not repository code."""
import os, random, sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np

from load import load, ratings

ROOT = Path.home() / "fow-sprint"
HERE = Path(__file__).parent
NET = None


def scan(game):
    global NET
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves, observation
    import induce
    if NET is None:
        NET = pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin"))
    board = FowBoard()
    know = induce.Knowledge.start(board)
    decisions, rows = [], []
    for t, uci in enumerate(game["moves"]):
        if board.king(True) is None or board.king(False) is None:
            break
        white = board.turn
        move = chess.Move.from_uci(uci)
        view = observation(board, white)
        lead = sum(induce.WORTH[p.piece_type] * (1 if p.color == white else -1) for p in board.piece_map().values())
        recs = induce.replies(board, know, view, fow_moves, t)
        scores = pywrap.opp_scores(board.fen(), NET, [induce.opp_class(white, r) for r, _ in recs])
        played = -1
        for k, (r, row) in enumerate(recs):
            if r.from_square == move.from_square and r.to_square == move.to_square:
                played = k
        if played >= 0 and len(recs) > 1:
            decisions.append((t, lead, len(recs), played))
            rows += [[s] + row for s, (_, row) in zip(scores, recs)]
        after = board.copy(stack=False)
        after.push(move)
        if after.king(True) is None or after.king(False) is None:
            break
        know = know.push(board, move, after, t, {True: observation(after, True), False: observation(after, False)})
        board = after
    return game["id"], game["white"], game["black"], decisions, np.asarray(rows, dtype=np.float32)


if __name__ == "__main__":
    cap = int(sys.argv[1]) if len(sys.argv) > 1 else 16
    since = sys.argv[2] if len(sys.argv) > 2 else "2026-11-08"
    rating = ratings()
    per = defaultdict(list)
    for g in load():
        if rating.get(g["white"], 0) >= 1850 and rating.get(g["black"], 0) >= 1850 and g["createdAt"] >= since:
            per[(g["white"], g["black"])].append(g)
    rng = random.Random(4)
    games = []
    for pair, gs in sorted(per.items()):
        rng.shuffle(gs)
        games += gs[:cap]
    print(f"{len(games)} games", flush=True)
    ids, whites, blacks, decisions, rows = [], [], [], [], []
    first = 0
    with Pool(int(os.environ.get("WORKERS", 3))) as pool:
        for n, (gid, w, b, decs, block) in enumerate(pool.imap_unordered(scan, games, chunksize=4)):
            for t, lead, count, played in decs:
                decisions.append((len(ids), t, lead, first, count, played))
                first += count
            ids.append(gid); whites.append(w); blacks.append(b); rows.append(block)
            if n % 200 == 0:
                print(n, first, flush=True)
    np.savez_compressed(HERE / f"build-{cap}.npz", ids=np.array(ids), white=np.array(whites), black=np.array(blacks),
                        decisions=np.asarray(decisions, dtype=np.int32), rows=np.concatenate(rows))
    print(f"{len(ids)} games, {len(decisions)} decisions, {first} reply rows")
