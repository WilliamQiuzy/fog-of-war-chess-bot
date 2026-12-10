"""Cross a set of books with one half of the opponent pool.  Books are walked as a trie for every game, so shared
prefixes are simulated once; every stop that is not a W or an L gets the depth-4 true-board value.
    python runbooks.py baseline            -> baseline-white.npz, baseline-black.npz (our real openings, test half)
    python runbooks.py teams               -> teams-white.npz, teams-black.npz (+ teams-books.json)
    python runbooks.py file BOOKS.json PART OUT_PREFIX   (BOOKS.json: [{"name":..,"white":bool,"book":[uci..]},..])
One-off analysis code, not repository code.
"""
import json, os, pickle, sys, time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import numpy as np

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))

OUTCOMES = ["W", "L", "even", "diverged", "book_end", "book_illegal", "game_end", "opp_illegal"]
CODE = {name: i for i, name in enumerate(OUTCOMES)}
LIT = {"": 0, "W": 1, "L": 2, "king": 3}
WORKERS = int(os.environ.get("WORKERS", 3))


class Node:
    __slots__ = ("children", "ends", "under")

    def __init__(self):
        self.children, self.ends, self.under = {}, [], []


def trie(books):
    root = Node()
    for i, book in enumerate(books):
        node = root
        node.under.append(i)
        for uci in book:
            node = node.children.setdefault(chess.Move.from_uci(uci), Node())
            node.under.append(i)
        node.ends.append(i)
    return root


def chunk(job):
    us, books, part, indices, depth = job
    import cross
    from cross import Game, opp_turn, our_turn, stop_value
    from sprint.starter_rules import FowBoard
    data = pickle.load(open(HERE / "pool.pkl", "rb"))
    games = data["pool"][part][not us]
    root = trie(books)
    n = len(indices)
    shape = (len(books), n)
    out = {"outcome": np.full(shape, -1, np.int8), "ply": np.zeros(shape, np.int8), "lit": np.zeros(shape, np.int8),
           "bal": np.zeros(shape, np.int16), "net": np.zeros(shape, np.int16), "value": np.zeros(shape, np.int16)}

    def record(col, which, stop, S):
        code = CODE[stop[0]]
        value = 0 if code < 2 else stop_value(S, us, depth)
        out["outcome"][which, col] = code
        out["ply"][which, col] = stop[1]
        out["lit"][which, col] = LIT[stop[2]]
        out["bal"][which, col] = stop[3]
        out["net"][which, col] = stop[4]
        out["value"][which, col] = value

    def walk(node, S, t, pend, G, col):
        if node.ends:
            record(col, node.ends, ("book_end", t, "", 0, 0), S)
        for move, child in node.children.items():
            S2 = S.copy(stack=False)
            stop = our_turn(S2, G, t, us, move)
            if stop:
                record(col, child.under, stop, S2)
                continue
            stop, pend2 = opp_turn(S2, G, t + 1, us, pend)
            if stop:
                record(col, child.under, stop, S2)
                continue
            walk(child, S2, t + 2, pend2, G, col)

    for col, index in enumerate(indices):
        G = Game(games[index], not us)
        S = FowBoard()
        t, pend = 0, False
        if not us:
            stop, pend = opp_turn(S, G, 0, us, False)
            if stop:
                record(col, root.under, stop, S)
                continue
            t = 1
        walk(root, S, t, pend, G, col)
    assert (out["outcome"] >= 0).all()
    return indices, out


def run(books, us, part, depth=4, workers=WORKERS, label=""):
    """books: list of UCI lists for colour `us`.  Returns arrays [book, game] over the whole half."""
    data = pickle.load(open(HERE / "pool.pkl", "rb"))
    games = data["pool"][part][not us]
    n = len(games)
    size = 50
    jobs = [(us, books, part, list(range(a, min(n, a + size))), depth) for a in range(0, n, size)]
    full = None
    started = time.time()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for done, (indices, out) in enumerate(pool.map(chunk, jobs), 1):
            if full is None:
                full = {k: np.zeros((len(books), n), v.dtype) for k, v in out.items()}
            for k, v in out.items():
                full[k][:, indices] = v
            if done % 10 == 0 or done == len(jobs):
                print(f"   {label} {done}/{len(jobs)} chunks, {time.time() - started:.0f}s", flush=True)
    full["team"] = np.array([g["white"] if not us else g["black"] for g in games])
    full["game_id"] = np.array([g["id"] for g in games])
    return full


def team_books(top=10, own=12, teams=("Greek Gift", "Knight Vision", "Farsight")):
    from load import load
    rows = []
    games = [g for g in load() if g["createdAt"] >= "2026-11-08"]
    for team in teams:
        for white in (True, False):
            counts = Counter()
            total = 0
            for g in games:
                if (g["white"] if white else g["black"]) != team:
                    continue
                seq = tuple((g["moves"][0::2] if white else g["moves"][1::2])[:own])
                if len(seq) == own:
                    counts[seq] += 1
                    total += 1
            for rank, (seq, count) in enumerate(counts.most_common(top), 1):
                rows.append({"name": f"{team} #{rank}", "team": team, "white": white, "book": list(seq), "count": count, "of": total,
                             "distinct": len(counts)})
    return rows


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "baseline":
        data = pickle.load(open(HERE / "pool.pkl", "rb"))
        for us in (True, False):
            name = "white" if us else "black"
            books = [b["book"] for b in data["books"][us]]
            full = run(books, us, "test", label=f"baseline {name}")
            np.savez_compressed(HERE / f"baseline-{name}.npz", book_id=np.array([b["id"] for b in data["books"][us]]), **full)
    elif mode == "teams":
        rows = team_books()
        json.dump(rows, open(HERE / "teams-books.json", "w"), indent=1)
        for us in (True, False):
            name = "white" if us else "black"
            sub = [r for r in rows if r["white"] == us]
            full = run([r["book"] for r in sub], us, "test", label=f"teams {name}")
            np.savez_compressed(HERE / f"teams-{name}.npz", book_name=np.array([r["name"] for r in sub]), **full)
    elif mode == "file":
        rows = json.load(open(sys.argv[2]))
        part, prefix = sys.argv[3], sys.argv[4]
        for us in (True, False):
            name = "white" if us else "black"
            sub = [r for r in rows if r["white"] == us]
            if not sub:
                continue
            full = run([r["book"] for r in sub], us, part, label=f"{prefix} {name} {part}")
            np.savez_compressed(HERE / f"{prefix}-{part}-{name}.npz", book_name=np.array([r["name"] for r in sub]), **full)
