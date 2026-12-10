"""The same judgement as dose-ladder.py for the moves the teams themselves played: how often the reply
could take the king or win a piece, by the rating of the team that moved.  FOW_ROOT as in dose-ladder.py.
    PYTHONPATH=. python team-risk.py GAMES
"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import chess

ROOT = Path(os.environ.get("FOW_ROOT", Path.home() / "fow"))

def one_game(job):
    moves, white_rating, black_rating = job
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard
    board = FowBoard()
    out = []
    for t, uci in enumerate(moves):
        white = board.turn
        move = chess.Move.from_uci(uci)
        board.push(move)
        if t < 6:
            continue
        king = board.king(white)
        lost = king is None or board.is_attacked_by(not white, king)
        out.append((white_rating if white else black_rating, black_rating if white else white_rating, bool(lost),
                    0 if lost else pywrap.capture_gain(board.fen())))
    return out

if __name__ == "__main__":
    from sprint.data.replay_store import _shard_paths, iter_shard_records
    games = int(sys.argv[1])
    board = json.loads((ROOT / "data/leaderboard-20261119T2223Z.json").read_text())
    rating = {p["id"]: p["rating"] for p in board["players"] if p.get("rating") is not None}
    names = {p["id"]: p.get("name") for p in board["players"]}
    jobs = []
    for shard in reversed(_shard_paths(ROOT / "data/replays", "compact")):
        for record in iter_shard_records(shard):
            w, b = rating.get(record.get("whitePlayerId")), rating.get(record.get("blackPlayerId"))
            if w is not None and b is not None and len(record["moves"]) >= 24:
                jobs.append((record["moves"], w, b))
        if len(jobs) >= games:
            break
    jobs = jobs[:games]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 9))) as pool:
        rows = [row for game in pool.map(one_game, jobs, chunksize=16) for row in game]
    print(f"{len(jobs)} games, {len(rows)} moves from move 4 on")
    for name, low, high in (("below 1600", 0, 1600), ("1600-1799", 1600, 1800), ("1800-1899", 1800, 1900), ("1900-1999", 1900, 2000), ("2000-2099", 2000, 2100), ("2100+", 2100, 9999)):
        for label, keep in (("vs anyone", lambda r: True), ("vs 1700+", lambda r: r[1] >= 1700)):
            g = [r for r in rows if low <= r[0] < high and keep(r)]
            if len(g) >= 500:
                n = len(g)
                print(f"  movers rated {name:10s} {label:9s}: {n:7d} moves | king lost {1000 * sum(r[2] for r in g) / n:5.1f}/1000 | reply wins a piece {1000 * sum(r[3] >= 300 for r in g) / n:6.1f}/1000 | a queen's worth {1000 * sum(r[3] >= 800 for r in g) / n:5.1f}/1000 | mean at risk {sum(r[3] for r in g) / n:5.1f} cp")
