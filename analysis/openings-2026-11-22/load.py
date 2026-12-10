"""Shared loader for the opening study: games between rated teams from the compact replay archive, capped per
pairing so that no one pair floods the sample.  One-off analysis code, not repository code."""
import glob, gzip, json, pickle, random
from collections import defaultdict
from pathlib import Path

ROOT = Path.home() / "fow-sprint"
CACHE = Path(__file__).with_name("games.pkl")


def ratings():
    lb = json.load(open(ROOT / "data/leaderboard-20261119T2223Z.json"))
    key = [k for k, v in lb.items() if isinstance(v, list)][0]
    return {(r.get("name") or r.get("teamName")): r["rating"] for r in lb[key] if r.get("rating") is not None}


def load(floor=1700, cap=400, min_plies=20):
    if CACHE.exists():
        return pickle.load(open(CACHE, "rb"))
    rating = ratings()
    per = defaultdict(list)
    for path in sorted(glob.glob(str(ROOT / "data/replays/compact-*.jsonl.gz"))):
        with gzip.open(path, "rt") as source:
            for line in source:
                d = json.loads(line)
                if rating.get(d["white"], 0) < floor or rating.get(d["black"], 0) < floor or d["white"] == d["black"]:
                    continue
                if len(d["moves"]) < min_plies or d["result"] not in ("1-0", "0-1", "1/2-1/2"):
                    continue
                per[(d["white"], d["black"])].append({k: d[k] for k in ("id", "createdAt", "white", "black", "whiteVersion", "blackVersion", "result", "reason", "moves")})
    rng = random.Random(3)
    games = []
    for pair, gs in sorted(per.items()):
        rng.shuffle(gs)
        games += gs[:cap]
    pickle.dump(games, open(CACHE, "wb"))
    return games


if __name__ == "__main__":
    from collections import Counter
    games = load()
    print(len(games), "games")
    teams = Counter()
    for g in games:
        teams[g["white"]] += 1; teams[g["black"]] += 1
    print(teams.most_common(40))
    print(min(g["createdAt"] for g in games)[:16], max(g["createdAt"] for g in games)[:16])
