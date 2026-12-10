"""The truth of a seat replay once more, by the tuned evaluation: for every legal move of every decision, a
depth-4 full-information search of the real position after it with eval-v4 (oracle.py), in centipawns for the
mover.  Output: one JSON line a game, {"id", "truth4": {ply: {uci: cp}}}.
    FOW_SEARCH_LIBRARY=~/fow-sprint/libs/s5/libfowsearch.dylib PYTHONPATH=.:<this folder> python relabel.py SEAT.jsonl OUT.jsonl
One-off analysis code, not repository code."""
import json, os, sys
from multiprocessing import Pool
from pathlib import Path

import chess

SEARCH = None


def one(line):
    global SEARCH
    from sprint.starter_rules import FowBoard
    from oracle import tuned_search
    if SEARCH is None:
        SEARCH = tuned_search(4)
    game = json.loads(line)
    out = {}
    for d in game["decisions"]:
        board = FowBoard(d["fen"])
        white = board.turn
        values = {}
        for uci in d["truth"]:
            after = board.copy(stack=False)
            after.push(chess.Move.from_uci(uci))
            if after.king(not white) is None:
                values[uci] = 30000
                continue
            try:
                values[uci] = -SEARCH(after.fen(), 4)
            except Exception:
                values[uci] = None
        out[str(d["ply"])] = values
    return {"id": game["id"], "truth4": out}


if __name__ == "__main__":
    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    done = {json.loads(line)["id"] for line in out.read_text().splitlines()} if out.exists() else set()
    lines = [line for line in source.read_text().splitlines() if json.loads(line)["id"] not in done]
    print(len(lines), "games", flush=True)
    with Pool(int(os.environ.get("WORKERS", 3))) as pool, out.open("a") as sink:
        for n, row in enumerate(pool.imap_unordered(one, lines)):
            sink.write(json.dumps(row) + "\n"); sink.flush()
            if n % 20 == 0:
                print(n, flush=True)
