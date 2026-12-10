"""Do we repeat ourselves?  The same measure as hist-determinism.py on our own ladder games (own-all.py file):
among our decisions whose whole information state recurs in another of our games of the same version, how
often the move is the same, by ply band -- and how many of our games share their first plies with another.
    PYTHONPATH=.:<this folder> python hist-own.py OWN.jsonl
One-off analysis code."""
import importlib, json, sys
from collections import Counter, defaultdict
from multiprocessing import Pool

hb = importlib.import_module("hist-build")
BANDS = (("ply<8", 0, 8), ("8-19", 8, 20), ("20-39", 20, 40), ("40+", 40, 10 ** 6))


def one(game):
    keys, moves = hb.keys(game["moves"])
    return game, keys, moves


if __name__ == "__main__":
    games = [json.loads(line) for line in open(sys.argv[1])]
    with Pool(8) as pool:
        done = pool.map(one, games)
    groups = defaultdict(list)       # (version, key) -> our moves there
    for game, keys, moves in done:
        ours = 0 if game["side"] == "white" else 1
        version = game[game["side"] + "Version"]
        for ply in range(ours, len(keys), 2):
            groups[(version, keys[ply])].append((ply, moves[ply]))
    for version in sorted({v for v, _ in groups}):
        print(f"version {version}: {sum(1 for g, _, _ in done if g[g['side'] + 'Version'] == version)} games")
        for label, low, high in BANDS:
            total = again = 0
            agree = 0.0
            for (v, _), rows in groups.items():
                if v != version or not low <= rows[0][0] < high:
                    continue
                total += len(rows)
                if len(rows) >= 2:
                    count = Counter(m for _, m in rows)
                    again += len(rows)
                    agree += sum(c * (c - 1) for c in count.values()) / (len(rows) - 1)
            print(f"   {label:6s} {total:6d} decisions, {again:5d} with a history that recurs; same move there {agree / again if again else float('nan'):.3f}")
