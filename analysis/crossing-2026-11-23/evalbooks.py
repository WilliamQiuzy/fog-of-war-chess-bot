"""Books through the group engine (pooled.py): per-game counts and the pooled estimate, with detail rows.
    python evalbooks.py validate                  engine's single counts == runbooks.py's per-game results (sample of our books)
    python evalbooks.py baseline [N]              our real openings (or a random N per colour) on the test half -> pooled-baseline-{white,black}.pkl
    python evalbooks.py file BOOKS.json PART PREFIX [REPS]   -> PREFIX-pooled-PART.pkl (REPS game-bootstrap replicates per book)
A result per book: {"cnt", "mass", "vcnt", "vmass", "support", "rows": [(team, code, ply, count, mass, value)]}.
One-off analysis code, not repository code.
"""
import json, os, pickle, random, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
WORKERS = int(os.environ.get("WORKERS", 3))
_CACHE = {}


def setup(us, part):
    key = (us, part)
    if key not in _CACHE:
        from cross import Game
        from pooled import teams_of
        data = pickle.load(open(HERE / "pool.pkl", "rb"))
        games = [Game(g, not us) for g in data["pool"][part][not us]]
        _CACHE[key] = (games, teams_of(games))
    return _CACHE[key]


def job(args):
    us, part, items, depth, reps, seed = args
    from pooled import Acc, Engine
    games, by_team = setup(us, part)
    out = []
    for index, book in items:
        moves = [chess.Move.from_uci(u) for u in book]
        acc = Acc(us, depth, detail=True)
        Engine(us, games).run(moves, by_team, acc)
        row = {"index": index, "cnt": acc.cnt, "mass": acc.mass, "vcnt": acc.vcnt, "vmass": acc.vmass, "support": acc.support, "rows": acc.rows}
        if reps:
            rng = np.random.default_rng(seed)        # the same resampled games for every book of the run
            boot = []
            for _ in range(reps):
                weights = np.zeros(len(games))
                for team, indices in by_team.items():
                    np.add.at(weights, rng.choice(indices, len(indices)), 1.0)
                a = Acc(us, 1, detail=False)
                Engine(us, games, weights.tolist()).run(moves, by_team, a)
                boot.append((a.mass, a.vmass))
            row["boot"] = boot
        out.append(row)
    return out


def run(books, us, part, depth=4, reps=0, seed=5, label="", workers=WORKERS):
    items = list(enumerate(books))
    size = max(1, min(8, len(items) // (workers * 2) or 1))
    jobs = [(us, part, items[a:a + size], depth, reps, seed) for a in range(0, len(items), size)]
    out = [None] * len(items)
    started = time.time()
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        for done, rows in enumerate(pool.map(job, jobs), 1):
            for row in rows:
                out[row["index"]] = row
            if done % 10 == 0 or done == len(jobs):
                print(f"   {label} {done}/{len(jobs)} jobs, {time.time() - started:.0f}s", flush=True)
    return out


if __name__ == "__main__":
    mode = sys.argv[1]
    data = pickle.load(open(HERE / "pool.pkl", "rb"))
    if mode == "validate":
        rng = random.Random(4)
        for us in (True, False):
            name = "white" if us else "black"
            base = np.load(HERE / f"baseline-{name}.npz")
            picks = rng.sample(range(len(data["books"][us])), 30)
            started = time.process_time()
            res = job((us, "test", [(i, data["books"][us][i]["book"]) for i in picks], 4, 0, 0))
            spent = time.process_time() - started
            for row in res:
                i = row["index"]
                want = [int((base["outcome"][i] == c).sum()) for c in range(8)]
                assert want == row["cnt"], (name, i, want, row["cnt"])
                assert abs(sum(row["mass"]) - 1.0) < 1e-9, sum(row["mass"])
                non = base["outcome"][i] >= 2
                assert abs(float(base["value"][i][non].sum()) - row["vcnt"]) < 1e-6, (float(base["value"][i][non].sum()), row["vcnt"])
                plies = {}
                for team, code, ply, count, mass, value in row["rows"]:
                    plies[(code, ply)] = plies.get((code, ply), 0) + count
                for (code, ply), count in plies.items():
                    assert int(((base["outcome"][i] == code) & (base["ply"][i] == ply)).sum()) == count
            print(f"{name}: engine counts, stop plies and depth-4 value sums equal runbooks.py's per-game results on {len(picks)} books x {base['outcome'].shape[1]} games "
                  f"({spent / len(picks):.2f} cpu-s per book)")
    elif mode == "baseline":
        for us in (True, False):
            name = "white" if us else "black"
            books = [b["book"] for b in data["books"][us]]
            if len(sys.argv) > 2:                      # a fixed random sample of our books
                books = random.Random(11).sample(books, int(sys.argv[2]))
            res = run(books, us, "test", label=f"pooled baseline {name}")
            pickle.dump(res, open(HERE / f"pooled-baseline-{name}.pkl", "wb"))
    elif mode == "file":
        rows = json.load(open(sys.argv[2]))
        part, prefix = sys.argv[3], sys.argv[4]
        reps = int(sys.argv[5]) if len(sys.argv) > 5 else 0
        out = {}
        for us in (True, False):
            sub = [r for r in rows if r["white"] == us]
            if sub:
                res = run([r["book"] for r in sub], us, part, reps=reps, label=f"{prefix} {'white' if us else 'black'} {part}")
                out["white" if us else "black"] = [dict(r, name=s["name"]) for r, s in zip(res, sub)]
        pickle.dump(out, open(HERE / f"{prefix}-pooled-{part}.pkl", "wb"))
