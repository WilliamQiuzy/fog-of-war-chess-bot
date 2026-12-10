"""The true value of each setting's picks in a seat-multi.py file: a depth-4 search of the real position after
the pick with the tuned evaluation (oracle.py), squashed as the search does; means at level material with the
paired difference to the first setting, resampled by game.
    FOW_SEARCH_LIBRARY=~/fow-sprint/libs/s5/libfowsearch.dylib PYTHONPATH=.:<this folder> python picks-value.py MULTI.jsonl
One-off analysis code."""
import json, math, random, sys
from multiprocessing import Pool

import chess

SEARCH = None


def one(line):
    global SEARCH
    from sprint.starter_rules import FowBoard
    from oracle import tuned_search
    if SEARCH is None:
        SEARCH = tuned_search(4)
    game = json.loads(line)
    out = []
    for d in game["decisions"]:
        if abs(d["balance"]) > 2 or d["in_check"]:
            continue
        board = FowBoard(d["fen"])
        white = board.turn
        values = {}
        for uci in set(d["picks"].values()) | {d["played"]}:
            after = board.copy(stack=False); after.push(chess.Move.from_uci(uci))
            if after.king(not white) is None:
                values[uci] = 1.0
            else:
                values[uci] = math.tanh(max(-3000, min(3000, -SEARCH(after.fen(), 4))) / 600.0)
        out.append(({name: values[uci] for name, uci in d["picks"].items()} | {"played": values[d["played"]]}, d["picks"]))
    return out


if __name__ == "__main__":
    lines = open(sys.argv[1]).read().splitlines()
    with Pool(3) as pool:
        games = pool.map(one, lines)
    names = list(games[0][0][0]) if games and games[0] else []
    base = names[0]
    rows = [r for g in games for r in g]
    print(f"{len(lines)} games, {len(rows)} decisions at level material")
    rng = random.Random(3)
    for name in names:
        mean = sum(r[0][name] for r in rows) / len(rows)
        diffs = []
        for _ in range(400):
            sample = [r for g in (games[rng.randrange(len(games))] for _ in games) for r in g]
            diffs.append(sum(r[0][name] - r[0][base] for r in sample) / max(1, len(sample)))
        diffs.sort()
        changed = sum(r[1].get(name) != r[1][base] for r in rows) / len(rows) if name != "played" else float("nan")
        print(f"   {name:8s} true value of picks {mean:+.4f}; against {base}: {sum(r[0][name] - r[0][base] for r in rows) / len(rows):+.4f} ({diffs[10]:+.4f} to {diffs[389]:+.4f}); picks that differ {changed:.1%}")
