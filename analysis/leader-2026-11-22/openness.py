"""How open is a team's camp to long-range men it cannot see?  After each of the team's moves at level material:
squares of its own half that an enemy bishop, rook or queen attacks; of those, by a man the team does not see;
its own pieces (not pawns) that such an unseen long-range man attacks; pawns left; files with no pawn of its
own; captures made so far by both sides.  Team / its opponents, by ply.
    PYTHONPATH=. python openness.py TEAM.jsonl MIN_VERSION MIN_OPPONENT_RATING [MAX_GAMES]
One-off analysis script, not repository code."""
import json, random, sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
WORTH = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
LONG = (chess.BISHOP, chess.ROOK, chess.QUEEN)


def one(game):
    from sprint.starter_rules import FowBoard, observation
    board = FowBoard()
    team_white = game["side"] == "white"
    rows = []
    captures = 0
    for t, uci in enumerate(game["moves"]):
        white = t % 2 == 0
        move = chess.Move.from_uci(uci)
        captures += board.piece_at(move.to_square) is not None
        board.push(move)
        if board.king(True) is None or board.king(False) is None:
            break
        lead = sum(WORTH[p.piece_type] * (1 if p.color else -1) for p in board.piece_map().values())
        if abs(lead) > 1:
            continue
        view = observation(board, white)
        hit, hit_unseen, pieces_hit = set(), set(), 0
        for sq, p in board.piece_map().items():
            if p.color == white or p.piece_type not in LONG:
                continue
            unseen = view[sq] == "?"
            for target in board.attacks(sq):
                rank = chess.square_rank(target) if white else 7 - chess.square_rank(target)
                if rank <= 3:
                    hit.add(target)
                    if unseen:
                        hit_unseen.add(target)
        for sq in hit_unseen:
            p = board.piece_at(sq)
            pieces_hit += p is not None and p.color == white and p.piece_type not in (chess.PAWN, chess.KING)
        pawns = [sq for sq, p in board.piece_map().items() if p.color == white and p.piece_type == chess.PAWN]
        open_files = 8 - len({chess.square_file(sq) for sq in pawns})
        rows.append((white == team_white, min(t // 10, 7), len(hit), len(hit_unseen), pieces_hit, len(pawns), open_files, captures))
    return rows


if __name__ == "__main__":
    source, least, floor = Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else 100000
    rating = {k: v[1] for k, v in json.loads((ROOT / "runs/analysis/scratchpad-2026-11-21/active.json").read_text()).items()}
    games = []
    for line in source.open():
        g = json.loads(line)
        other = g["black"] if g["side"] == "white" else g["white"]
        if g[g["side"] + "Version"] >= least and g.get("tc", [180.0, 2.0]) == [180.0, 2.0] and rating.get(other, 0.0) >= floor and len(g["moves"]) >= 20:
            games.append(g)
    random.Random(7).shuffle(games)
    games = games[:limit]
    acc = defaultdict(lambda: [0] * 7)
    with Pool(3) as pool:
        for rows in pool.imap_unordered(one, games, chunksize=8):
            for mine, bucket, *values in rows:
                a = acc[(mine, bucket)]
                a[0] += 1
                for i, v in enumerate(values):
                    a[i + 1] += v
    print(f"== {games[0][games[0]['side']]}: {len(games)} games against teams rated {floor:.0f}+; level material; team / its opponents")
    print("   ply    own-half squares a long-range enemy hits   ... by one it does not see   own pieces so hit   pawns left      files without own pawn   captures so far")
    for bucket in range(1, 7):
        a, b = acc[(True, bucket)], acc[(False, bucket)]
        if a[0] < 50 or b[0] < 50:
            continue
        cell = lambda i: f"{a[i] / a[0]:5.2f} / {b[i] / b[0]:5.2f}"
        print(f"   {bucket * 10:3d}+   {cell(1)}                              {cell(2)}              {cell(3)}       {cell(4)}   {cell(5)}            {a[6] / a[0]:5.2f}")
