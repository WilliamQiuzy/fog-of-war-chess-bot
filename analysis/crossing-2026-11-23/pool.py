"""Opponent pool and our books for the crossing study.

Pool: archive games since 2026-11-08 whose opponent seat is a team rated 1850+ (the other seat any 1700+ team).
Every game is put in the design or the test half at random (by game, so a game used for both seats stays in one
half); then the same number K of games is drawn for every (team, colour, half), so all teams weigh alike.
Books: the first 15 own moves of each of our v9/v10 ladder games, in the colour we had.
Writes pool.pkl.  One-off analysis code, not repository code.
"""
import glob, json, pickle, random, sys
from collections import defaultdict
from pathlib import Path

from load import load, ratings

HERE = Path(__file__).parent
ROOT = Path.home() / "fow-sprint"
SINCE = "2026-11-08"
FLOOR = 1850
K = 200
TEAM = "Preface"
VERSIONS = (9, 10)
OWN = 15


def build():
    rating = ratings()
    strong = sorted(t for t, r in rating.items() if r >= FLOOR)
    games = sorted((g for g in load() if g["createdAt"] >= SINCE), key=lambda g: g["id"])
    rng = random.Random(20261123)
    half = {g["id"]: ("design" if rng.random() < 0.5 else "test") for g in games}
    cells = defaultdict(list)
    for g in games:
        for opp_white in (True, False):
            team = g["white"] if opp_white else g["black"]
            if team in strong:
                cells[(team, opp_white, half[g["id"]])].append(g)
    least = min(len(v) for v in cells.values())
    k = min(K, least)
    pool = {"design": {True: [], False: []}, "test": {True: [], False: []}}
    for (team, opp_white, part), gs in sorted(cells.items()):
        rng.shuffle(gs)
        pool[part][opp_white] += gs[:k]
    books = {True: [], False: []}
    real = []
    for path in sorted(glob.glob(str(ROOT / "data/ladder/games/*.json"))):
        d = json.load(open(path))
        if TEAM not in (d["white"], d["black"]):
            continue
        white = d["white"] == TEAM
        if d["whiteVersion" if white else "blackVersion"] not in VERSIONS:
            continue
        moves = [f["move"] for f in d["frames"][1:]]
        own = moves[0::2] if white else moves[1::2]
        other = d["black"] if white else d["white"]
        row = {"id": d["id"], "white": white, "opponent": other, "opponent_rating": rating.get(other),
               "version": d["whiteVersion" if white else "blackVersion"], "result": d["result"], "book": own[:OWN], "moves": moves,
               "createdAt": d.get("createdAt")}
        books[white].append(row)
    out = {"pool": pool, "books": books, "strong": strong, "rating": {t: rating[t] for t in strong}, "k": k, "least": least}
    pickle.dump(out, open(HERE / "pool.pkl", "wb"))
    return out


if __name__ == "__main__":
    out = build()
    print("teams", len(out["strong"]), "k per (team, colour, half)", out["k"], "smallest cell", out["least"])
    for part in ("design", "test"):
        for opp_white in (True, False):
            gs = out["pool"][part][opp_white]
            print(part, "opponent white" if opp_white else "opponent black", len(gs), "games,", len({g["id"] for g in gs}), "distinct")
    both = {g["id"] for ow in (True, False) for g in out["pool"]["design"][ow]} & {g["id"] for ow in (True, False) for g in out["pool"]["test"][ow]}
    print("games in both halves:", len(both))
    for white in (True, False):
        bs = out["books"][white]
        print("our books as", "white" if white else "black", len(bs), "of which against 1850+:", sum(1 for b in bs if (b["opponent_rating"] or 0) >= FLOOR),
              "short (<15 own moves):", sum(1 for b in bs if len(b["book"]) < OWN), "distinct:", len({tuple(b["book"]) for b in bs}))
