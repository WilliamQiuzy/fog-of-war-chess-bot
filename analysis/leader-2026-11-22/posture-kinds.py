"""Posture by ply, a team against the teams it meets: at level material, after each of the team's moves, how many
of its pieces (not pawns, not the king) stand in the far half, how many of its pieces and pawns the opponent
sees, how many of its pieces an enemy attacks, how many are unguarded, how many enemy pieces it sees itself --
and the same counts for the opponent after the opponent's moves in the same games.
    PYTHONPATH=. python posture.py TEAM.jsonl MIN_VERSION MIN_OPPONENT_RATING [MAX_GAMES]
One-off analysis script, not repository code."""
import json, random, sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
WORTH = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}


def one(game):
    from sprint.starter_rules import FowBoard, observation
    board = FowBoard()
    team_white = game["side"] == "white"
    rows = []
    for t, uci in enumerate(game["moves"]):
        white = t % 2 == 0
        board.push(chess.Move.from_uci(uci))
        if board.king(True) is None or board.king(False) is None:
            break
        lead = sum(WORTH[p.piece_type] * (1 if p.color else -1) for p in board.piece_map().values())
        if abs(lead) > 1:
            continue
        seen_by_other = observation(board, not white)
        seen_by_me = observation(board, white)
        far = seen = attacked = loose = king_moved = 0
        kinds = {chess.QUEEN: 0, chess.ROOK: 0, chess.BISHOP: 0, chess.KNIGHT: 0}
        queen_rank = -1
        for sq, p in board.piece_map().items():
            if p.color != white:
                continue
            if seen_by_other[sq] != "?":
                seen += 1
            if p.piece_type in (chess.PAWN, chess.KING):
                continue
            rank = chess.square_rank(sq) if white else 7 - chess.square_rank(sq)
            far += rank >= 4
            kinds[p.piece_type] += rank >= 4
            if p.piece_type == chess.QUEEN:
                queen_rank = rank
            attacked += bool(board.attackers(not white, sq))
            loose += not board.attackers(white, sq)
        theirs_seen = sum(1 for sq, p in board.piece_map().items() if p.color != white and seen_by_me[sq] != "?")
        mover = board.piece_at(chess.Move.from_uci(uci).to_square)
        rows.append((white == team_white, min(t // 10, 7), kinds[chess.QUEEN], kinds[chess.ROOK], kinds[chess.BISHOP], kinds[chess.KNIGHT],
                     int(queen_rank >= 2), int(queen_rank >= 0), 0))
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
    acc = defaultdict(lambda: [0] * 8)
    with Pool(2) as pool:
        for rows in pool.imap_unordered(one, games, chunksize=8):
            for mine, bucket, *values in rows:
                a = acc[(mine, bucket)]
                a[0] += 1
                for i, v in enumerate(values):
                    a[i + 1] += v
    print(f"== {games[0][games[0]['side']]}: {len(games)} games against teams rated {floor:.0f}+; level material; team / its opponents")
    print("   ply      moves      queen far half       rook far half            bishop far half   knight far half    queen off its first two ranks   has a queen")
    for bucket in range(8):
        a, b = acc[(True, bucket)], acc[(False, bucket)]
        if a[0] < 50 or b[0] < 50:
            continue
        cell = lambda i: f"{a[i] / a[0]:5.2f} / {b[i] / b[0]:5.2f}"
        print(f"   {bucket * 10:3d}+  {a[0]:5d}/{b[0]:5d}   {cell(1)}        {cell(2)}           {cell(3)}     {cell(4)}      {cell(5)}    {cell(6)}   {cell(7)}")
