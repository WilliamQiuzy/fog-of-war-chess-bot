"""Can a team be told from how long it thinks?  Think times per move from the archived clocks of the last DAYS days,
a histogram per team and stretch of the game, and how well the first K moves of a held-out game name the team."""
import datetime, math, os, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from sprint.data.replay_store import _shard_paths, iter_shard_records
DAYS = float(sys.argv[1]) if len(sys.argv) > 1 else 14.0
ROOT = Path(os.environ.get("FOW_ROOT", Path.home() / "fow-sprint"))
EDGES = np.array([0.02, 0.05, 0.1, 0.2, 0.4, 0.7, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 15.0])
def stretch(n):   # which part of the game a move belongs to
    return 0 if n < 3 else 1 if n < 8 else 2 if n < 16 else 3
games = []
latest = 0.0
for path in _shard_paths(ROOT / "data/replays", "compact"):
    for r in iter_shard_records(path):
        if len(r.get("moves") or []) < 16 or r.get("tc") != [180.0, 2.0]:
            continue
        when = datetime.datetime.fromisoformat(str(r["createdAt"])[:19]).timestamp() / 86400.0
        latest = max(latest, when)
        clocks = r["clocks"]
        used = [[], []]
        for ply in range(len(r["moves"])):
            side = ply % 2
            used[side].append(max(0.0, clocks[ply][side] - clocks[ply + 1][side] + 2.0))
        games.append((when, (r["whitePlayerId"], r["whiteVersion"]), (r["blackPlayerId"], r["blackVersion"]), used, r["white"], r["black"]))
games = [g for g in games if g[0] >= latest - DAYS]
print(len(games), "games in the last", DAYS, "days")
count = defaultdict(int); name = {}
for g in games:
    for side in (0, 1):
        count[g[1 + side][0]] += 1; name[g[1 + side][0]] = g[4 + side]
teams = [t for t, c in sorted(count.items(), key=lambda kv: -kv[1]) if c >= 60][:48]
index = {t: i for i, t in enumerate(teams)}
print(len(teams), "teams with 60+ games")
hist = np.ones((len(teams), 4, len(EDGES) + 1))   # one pseudo-count per bin
held = []
for n, g in enumerate(games):
    for side in (0, 1):
        team = g[1 + side][0]
        if team not in index:
            continue
        if n % 5 == 0:
            held.append((index[team], g[3][side]))
            continue
        for move, seconds in enumerate(g[3][side]):
            hist[index[team], stretch(move), np.searchsorted(EDGES, seconds)] += 1
logp = np.log(hist / hist.sum(axis=2, keepdims=True))
prior = np.log(np.array([count[t] for t in teams], dtype=float) / sum(count[t] for t in teams))
for k in (1, 2, 3, 5, 8, 12, 20):
    right = 0; mass = 0.0; total = 0
    for truth, used in held:
        if len(used) < k:
            continue
        score = prior.copy()
        for move in range(k):
            score += logp[:, stretch(move), np.searchsorted(EDGES, used[move])]
        post = np.exp(score - score.max()); post /= post.sum()
        right += int(post.argmax() == truth); mass += post[truth]; total += 1
    print(f"  after {k:2d} of its moves: the right team first {right / total:5.1%} | mean probability on the right team {mass / total:5.1%}   ({total} held-out seats)")
print("median seconds per move (moves 3-15):", {name[t][:14]: round(float(np.median([s for g in games for side in (0, 1) if g[1 + side][0] == t for s in g[3][side][3:16]])), 2) for t in teams[:16]})
