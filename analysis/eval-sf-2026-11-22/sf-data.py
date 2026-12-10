"""Fitting data for an evaluation that is taught chess instead of ladder results: positions of archived games
between teams rated MIN_RATING or more, each with the search library's feature counts (as tune_eval uses them)
and Stockfish's score for the side to move at a small depth.  Positions that ordinary chess does not allow
(the side to move could take the king) are left out.
    PYTHONPATH=. python sf-data.py OUT_DIR GAMES MIN_RATING [DEPTH] [EVERY]
Writes OUT_DIR/sf-NNNNN.npz (board, feat, phase, sf, result, game).  One-off analysis script, not repository code.
"""
import glob, gzip, json, os, random, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import chess.engine
import numpy as np

ROOT = Path.home() / "fow-sprint"
RESULT = {"1-0": 2, "0-1": 0, "1/2-1/2": 1}
MATE = 3000


def shard(job):
    index, games, out, depth, every = job
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard
    width = 2 * len(pywrap.eval_layout())
    engine = chess.engine.SimpleEngine.popen_uci("/opt/homebrew/bin/stockfish")
    engine.configure({"Threads": 1, "Hash": 32})
    parts = {key: [] for key in ("board", "feat", "phase", "sf", "result", "game")}
    try:
        for number, game in games:
            moves = game["moves"]
            try:
                rows, boards, features, phases = pywrap.game_features(moves)
            except pywrap.SearchError:
                continue
            if rows != len(moves):
                continue
            boards = np.frombuffer(boards, dtype=np.uint8, count=rows * 64).reshape(rows, 64)
            feats = np.frombuffer(features, dtype=np.int16, count=rows * width).reshape(rows, width)
            phases = np.frombuffer(phases, dtype=np.int32, count=rows)
            white_result = RESULT[game["result"]]
            truth = FowBoard()
            for ply, uci in enumerate(moves):
                if ply >= 6 and ply % every == number % every:
                    board = chess.Board(truth.fen())
                    if board.status() == chess.STATUS_VALID and not board.is_game_over():
                        try:
                            info = engine.analyse(board, chess.engine.Limit(depth=depth))
                            score = info["score"].pov(board.turn).score(mate_score=MATE)
                        except chess.engine.EngineError:
                            score = None
                        if score is not None:
                            parts["board"].append(boards[ply].copy())
                            parts["feat"].append(np.clip(feats[ply], -128, 127).astype(np.int8))
                            parts["phase"].append(phases[ply])
                            parts["sf"].append(max(-MATE, min(MATE, score)))
                            parts["result"].append(white_result if ply % 2 == 0 else 2 - white_result)
                            parts["game"].append(number)
                truth.push(chess.Move.from_uci(uci))
    finally:
        engine.quit()
    np.savez_compressed(Path(out) / f"sf-{index:05d}.npz", board=np.array(parts["board"], dtype=np.uint8),
                        feat=np.array(parts["feat"], dtype=np.int8), phase=np.array(parts["phase"], dtype=np.uint8),
                        sf=np.array(parts["sf"], dtype=np.int16), result=np.array(parts["result"], dtype=np.uint8),
                        game=np.array(parts["game"], dtype=np.int64), names=np.array(pywrap.eval_layout()))
    return index, len(parts["sf"])


if __name__ == "__main__":
    out, limit, floor = Path(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3])
    depth = int(sys.argv[4]) if len(sys.argv) > 4 else 8
    every = int(sys.argv[5]) if len(sys.argv) > 5 else 2
    rating = {k: v[1] for k, v in json.loads((ROOT / "runs/analysis/scratchpad-2026-11-21/active.json").read_text()).items()}
    strong = {k for k, v in rating.items() if v >= floor}
    pairs, games = {}, []
    for path in sorted(glob.glob(str(ROOT / "data/replays/compact-*.jsonl.gz")), reverse=True):
        with gzip.open(path, "rt") as source:
            for line in source:
                d = json.loads(line)
                if d["white"] in strong and d["black"] in strong and d["result"] in RESULT and len(d["moves"]) >= 30:
                    key = tuple(sorted((d["white"], d["black"])))
                    if pairs.get(key, 0) < 60:
                        pairs[key] = pairs.get(key, 0) + 1
                        games.append(d)
        if len(games) >= limit * 2:
            break
    random.Random(21).shuffle(games)
    games = list(enumerate(games[:limit]))
    workers = int(os.environ.get("WORKERS", 5))
    size = 200
    jobs = [(i, games[i * size:(i + 1) * size], str(out), depth, every) for i in range((len(games) + size - 1) // size)]
    print(f"{len(games)} games in {len(jobs)} shards, depth {depth}, every {every} plies", flush=True)
    total = 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for index, rows in pool.map(shard, jobs):
            total += rows
            print(f"shard {index}: {rows} positions ({total} so far)", flush=True)
