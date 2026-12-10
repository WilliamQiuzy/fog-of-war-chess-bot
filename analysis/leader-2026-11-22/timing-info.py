"""Does a team's thinking time say anything about the move it made?  For each strong team, over its archived
games at 180+2: the mutual information (nats a move) between its time for a move (deciles, per team) and what
the move was -- a capture or not, gave check or not, the piece moved, and the three together -- for moves
from ply 12 on that were not the reply to a check and had the clock above 20 s.
    PYTHONPATH=. python timing-info.py MIN_RATING GAMES_PER_TEAM
One-off analysis script, not repository code.
"""
import collections, glob, gzip, json, math, random, sys
from multiprocessing import Pool
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"


def one(job):
    team, game = job
    from sprint.starter_rules import FowBoard
    white = game["white"] == team
    me = 0 if white else 1
    board = FowBoard()
    rows = []
    clocks = game["clocks"]
    for t, uci in enumerate(game["moves"]):
        move = chess.Move.from_uci(uci)
        if (t % 2 == 0) == white and t >= 12 and t + 1 < len(clocks) and clocks[t][me] > 20:
            used = clocks[t][me] + 2.0 - clocks[t + 1][me]
            king = board.king(white)
            in_check = king is not None and board.is_attacked_by(not white, king)
            piece = board.piece_at(move.from_square)
            capture = board.piece_at(move.to_square) is not None
            after = board.copy(); after.push(move)
            their = after.king(not white)
            check = their is not None and after.is_attacked_by(white, their)
            if piece is not None and not in_check:
                rows.append((used, int(capture), int(check), piece.piece_type))
        board.push(move)
    return team, rows


def information(pairs):
    n = len(pairs)
    joint = collections.Counter(pairs)
    left = collections.Counter(a for a, _ in pairs)
    right = collections.Counter(b for _, b in pairs)
    return sum(c / n * math.log(c * n / (left[a] * right[b])) for (a, b), c in joint.items())


if __name__ == "__main__":
    floor, per_team = float(sys.argv[1]), int(sys.argv[2])
    rating = {k: v[1] for k, v in json.loads((ROOT / "runs/analysis/scratchpad-2026-11-21/active.json").read_text()).items()}
    strong = {k for k, v in rating.items() if v >= floor}
    games = collections.defaultdict(list)
    for path in sorted(glob.glob(str(ROOT / "data/replays/compact-*.jsonl.gz")), reverse=True)[:60]:
        with gzip.open(path, "rt") as source:
            for line in source:
                d = json.loads(line)
                if d["tc"] != [180.0, 2.0] or len(d["moves"]) < 30 or d["createdAt"] < "2026-11-05":
                    continue
                for side in ("white", "black"):
                    if d[side] in strong and len(games[d[side]]) < per_team * 4:
                        games[d[side]].append(d)
    jobs = []
    rng = random.Random(3)
    for team, pool in games.items():
        rng.shuffle(pool)
        jobs += [(team, g) for g in pool[:per_team]]
    data = collections.defaultdict(list)
    with Pool(3) as pool:
        for team, rows in pool.imap_unordered(one, jobs, chunksize=8):
            data[team] += rows
    print(f"{'team':22s} {'moves':>6s}  time p10/p50/p90   capture   check   piece    all three   (nats a move)")
    for team in sorted(data, key=lambda k: -rating[k]):
        rows = data[team]
        if len(rows) < 800:
            continue
        times = sorted(r[0] for r in rows)
        edges = [times[int(len(times) * q / 10)] for q in range(1, 10)]
        bucket = lambda x: sum(x > e for e in edges)
        t = [bucket(r[0]) for r in rows]
        # bias of the plug-in estimate: about (rows - 1)(columns - 1) / 2n
        def info(values, cells):
            return information(list(zip(t, values))) - 9 * (cells - 1) / (2 * len(rows))
        print(f"{team[:22]:22s} {len(rows):6d}  {times[len(times) // 10]:4.1f} {times[len(times) // 2]:4.1f} {times[9 * len(times) // 10]:4.1f}    "
              f"{info([r[1] for r in rows], 2):6.3f}  {info([r[2] for r in rows], 2):6.3f}  {info([r[3] for r in rows], 6):6.3f}  {info([(r[1], r[2], r[3]) for r in rows], 24):8.3f}")
