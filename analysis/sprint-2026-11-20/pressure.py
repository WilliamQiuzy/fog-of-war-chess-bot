"""For the strongest ladder teams: how often they lose their own king per 1000 moves, and how they make
opponents lose theirs — the checks they give from where the opponent does not see, and how those end.
    FOW_ROOT=... PYTHONPATH=. python pressure.py GAMES MIN_OPPONENT
"""
import json, os, sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import chess

ROOT = Path(os.environ.get("FOW_ROOT", Path.home() / "fow"))
PAIR_CAP = int(os.environ.get("PAIR_CAP", 60))

def one_game(job):
    moves, white_id, black_id = job
    from sprint.starter_rules import FowBoard, observation
    board = FowBoard()
    out = []
    for t, uci in enumerate(moves):
        white = board.turn
        mover, other = (white_id, black_id) if white else (black_id, white_id)
        king = board.king(white)
        attackers = list(board.attackers(not white, king)) if king is not None else []
        kind = 0
        if attackers:
            view = observation(board, white)
            kind = 1 if all(view[a] == "?" for a in attackers) else 2   # 1: unseen attacker(s) only, 2: seen
        board.push(chess.Move.from_uci(uci))
        king = board.king(white)
        lost = king is None or board.is_attacked_by(not white, king)
        out.append((mover, other, kind, bool(lost)))
    return out

if __name__ == "__main__":
    from sprint.data.replay_store import _shard_paths, iter_shard_records
    games, floor = int(sys.argv[1]), float(sys.argv[2])
    board = json.loads((ROOT / "data/leaderboard-20261119T2223Z.json").read_text())
    rating = {p["id"]: p["rating"] for p in board["players"] if p.get("rating") is not None}
    names = {p["id"]: str(p.get("name")) for p in board["players"]}
    jobs = []
    per_pair = defaultdict(int)
    for shard in reversed(_shard_paths(ROOT / "data/replays", "compact")):
        for record in iter_shard_records(shard):
            w, b = record.get("whitePlayerId"), record.get("blackPlayerId")
            pair = tuple(sorted((str(w), str(b))))
            if min(rating.get(w, 0), rating.get(b, 0)) >= floor and len(record["moves"]) >= 20 and per_pair[pair] < PAIR_CAP:
                per_pair[pair] += 1  # no pair of teams may flood the sample (two of them fill the newest shards)
                jobs.append((record["moves"], w, b))
        if len(jobs) >= games:
            break
    jobs = jobs[:games]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 9))) as pool:
        rows = [row for game in pool.map(one_game, jobs, chunksize=16) for row in game]
    own = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0]); given = defaultdict(lambda: [0, 0, 0, 0, 0, 0, 0])
    for mover, other, kind, lost in rows:
        for table, key in ((own, mover), (given, other)):
            s = table[key]
            s[0] += 1; s[1] += lost
            s[2] += kind == 1; s[3] += kind == 1 and lost
            s[4] += kind == 2; s[5] += kind == 2 and lost
            s[6] += kind == 0 and lost
    print(f"{len(jobs)} games between teams rated {floor:.0f}+; per 1000 moves")
    print(f"{'team':22s} rating |  OWN king lost = walked in + unseen check + seen check | unseen checks faced (lost) || OPPONENTS' king lost = walked in + unseen + seen | unseen checks given (won)")
    for team in sorted(own, key=lambda k: -rating.get(k, 0)):
        a, b = own[team], given[team]
        if a[0] < 3000:
            continue
        f = lambda s: (1000 * s[1] / s[0], 1000 * s[6] / s[0], 1000 * s[3] / s[0], 1000 * s[5] / s[0], 1000 * s[2] / s[0], s[3] / max(1, s[2]))
        x, y = f(a), f(b)
        print(f"{names.get(team, '?')[:22]:22s} {rating.get(team, 0):6.0f} | {x[0]:5.1f} = {x[1]:4.1f} + {x[2]:4.1f} + {x[3]:4.1f} | {x[4]:5.1f} ({x[5]:4.0%}) || {y[0]:5.1f} = {y[1]:4.1f} + {y[2]:4.1f} + {y[3]:4.1f} | {y[4]:5.1f} ({y[5]:4.0%})")
