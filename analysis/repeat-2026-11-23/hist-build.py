"""Information-state keys for archived games.  Before every ply the referee shows each player its view; a
side's key before its move at ply t is a hash of its colour, every view it has been shown up to ply t and
every move it has played -- all its move can depend on except the clock.  Two decisions with the same key
were made by players who had been shown exactly the same game.
    PYTHONPATH=. python hist-build.py OUT_DIR SINCE [FLOOR]
Takes every archived game created at SINCE (ISO date) or later in which at least one side is rated FLOOR
(default 1700) or more, the usual time control, a normal result.  Writes OUT_DIR/part-NNN.npz: per decision
`game` (index into the per-game arrays), `ply`, `key` (uint64), `move` ((from * 64 + to) * 8 + promotion);
per game `id`, `created`, `white`, `black`, `white_version`, `black_version`, `result` (White's: 2 win,
1 draw, 0 loss), `plies`, `reason`.  One-off analysis code, not repository code."""
import glob, gzip, hashlib, json, os, sys
from multiprocessing import Pool
from pathlib import Path

import chess
import numpy as np

ROOT = Path.home() / "fow-sprint"
RESULT = {"1-0": 2, "1/2-1/2": 1, "0-1": 0}
SHARD = 2000


def ratings():
    lb = json.load(open(ROOT / "data/leaderboard-20261119T2223Z.json"))
    rows = [v for v in lb.values() if isinstance(v, list)][0]
    return {(r.get("name") or r.get("teamName")): r["rating"] for r in rows if r.get("rating") is not None}


def keys(moves):
    """Per ply: the mover's key and the move code; stops at the first move the rules reject."""
    from sprint.starter_rules import FowBoard, observation
    board = FowBoard()
    state = {True: hashlib.blake2b(b"white", digest_size=16).digest(), False: hashlib.blake2b(b"black", digest_size=16).digest()}
    out_keys, out_moves = [], []
    for uci in moves:
        if board.king(True) is None or board.king(False) is None:
            break
        for side in (True, False):
            state[side] = hashlib.blake2b(state[side] + observation(board, side).encode(), digest_size=16).digest()
        mover = board.turn
        move = chess.Move.from_uci(uci)
        out_keys.append(int.from_bytes(state[mover][:8], "big"))
        out_moves.append((move.from_square * 64 + move.to_square) * 8 + (move.promotion or 0))
        state[mover] = hashlib.blake2b(state[mover] + uci.encode(), digest_size=16).digest()
        board.push(move)
    return out_keys, out_moves


def shard(job):
    index, games, out = job
    rows = {"game": [], "ply": [], "key": [], "move": []}
    for g, record in enumerate(games):
        ks, ms = keys(record["moves"])
        rows["game"] += [g] * len(ks)
        rows["ply"] += list(range(len(ks)))
        rows["key"] += ks
        rows["move"] += ms
    np.savez_compressed(
        Path(out) / f"part-{index:03d}.npz",
        game=np.asarray(rows["game"], dtype=np.int32), ply=np.asarray(rows["ply"], dtype=np.int16),
        key=np.asarray(rows["key"], dtype=np.uint64), move=np.asarray(rows["move"], dtype=np.int32),
        id=np.asarray([r["id"] for r in games]), created=np.asarray([r["createdAt"][:19] for r in games]),
        white=np.asarray([r["white"] for r in games]), black=np.asarray([r["black"] for r in games]),
        white_version=np.asarray([r["whiteVersion"] or 0 for r in games], dtype=np.int32),
        black_version=np.asarray([r["blackVersion"] or 0 for r in games], dtype=np.int32),
        result=np.asarray([RESULT[r["result"]] for r in games], dtype=np.int8),
        plies=np.asarray([len(r["moves"]) for r in games], dtype=np.int16),
        reason=np.asarray([r.get("reason") or "" for r in games]))
    return len(games), len(rows["key"])


if __name__ == "__main__":
    out, since = Path(sys.argv[1]), sys.argv[2]
    floor = float(sys.argv[3]) if len(sys.argv) > 3 else 1700.0
    out.mkdir(parents=True, exist_ok=True)
    rating = ratings()
    games = []
    for path in sorted(glob.glob(str(ROOT / "data/replays/compact-*.jsonl.gz"))):
        with gzip.open(path, "rt") as source:
            for line in source:
                d = json.loads(line)
                if d["createdAt"] < since or d["result"] not in RESULT or d["tc"] != [180.0, 2.0] or len(d["moves"]) < 2:
                    continue
                if max(rating.get(d["white"], 0.0), rating.get(d["black"], 0.0)) < floor or d["white"] == d["black"]:
                    continue
                games.append({k: d[k] for k in ("id", "createdAt", "white", "black", "whiteVersion", "blackVersion", "result", "reason", "moves")})
    games.sort(key=lambda r: (r["createdAt"], r["id"]))
    print(f"{len(games)} games from {games[0]['createdAt'][:16]} to {games[-1]['createdAt'][:16]}", flush=True)
    jobs = [(i // SHARD, games[i:i + SHARD], str(out)) for i in range(0, len(games), SHARD)]
    total = 0
    with Pool(int(os.environ.get("WORKERS", 8))) as pool:
        for n, (count, rows) in enumerate(pool.imap_unordered(shard, jobs)):
            total += rows
            print(f"{n + 1} of {len(jobs)} shards, {total} decisions", flush=True)
