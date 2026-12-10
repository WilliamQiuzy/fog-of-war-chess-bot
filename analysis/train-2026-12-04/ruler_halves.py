"""v12 on the ruler by halves of its ladder run and by opponent band: own regret, theirs, net, large errors.  Scratch.

    python halves.py DATA_DIR LEADERBOARD V12_GAMES_JSON
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sprint.data.build_dataset import game_index_for

ME = "<team-player-id>"
STEPS, UNKNOWN, LARGE = 250, 255, 0.15
folder, leaderboard, listed = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
teams = json.loads((folder / "teams.json").read_text())
us = teams[ME]
rating = {teams[p["id"]]: float(p["rating"] or 0) for p in json.loads(leaderboard.read_text())["players"] if p["id"] in teams}
when = {g["id"]: g["createdAt"] for g in json.loads(listed.read_text())}
order = {game: place for place, game in enumerate(sorted(when, key=when.get))}

per = {}   # game id -> [own regret sum, own moves, own large, their regret sum, their moves, their large, opponent, version, points]
for path in sorted(folder.glob("ds-*.npz")):
    with np.load(path, allow_pickle=True) as data:
        flat, truth, pointer = data["legal_flat"].astype(np.int64), data["legal_truth"].astype(np.int64), data["legal_ptr"].astype(np.int64)
        n = len(pointer) - 1
        owner = np.repeat(np.arange(n), np.diff(pointer))
        known = truth != UNKNOWN
        best = np.full(n, -1, dtype=np.int64)
        np.maximum.at(best, owner[known], truth[known])
        played = flat == (data["move_from"].astype(np.int64) * 64 + data["move_to"].astype(np.int64))[owner]
        regret = np.full(n, np.nan)
        regret[owner[played & known]] = (best[owner] - truth)[played & known] / STEPS
        team, opp, version, opp_version, result = (data[k] for k in ("team", "opp", "version", "opp_version", "result"))
        name = {game_index_for(str(g)): str(g) for g in data["g_id"]}
        index = data["game"]
        for i in range(n):
            if np.isnan(regret[i]):
                continue
            ours = team[i] == us
            game = name[int(index[i])]
            row = per.setdefault(game, [0.0, 0, 0, 0.0, 0, 0, int(opp[i] if ours else team[i]), int(version[i] if ours else opp_version[i]), None])
            base = 0 if ours else 3
            row[base] += regret[i]
            row[base + 1] += 1
            row[base + 2] += regret[i] >= LARGE
            if ours and row[8] is None:
                row[8] = float(result[i])


def band(x):
    return "2000+" if x >= 2000 else "1900s" if x >= 1900 else "1800s" if x >= 1800 else "1700s" if x >= 1700 else "<1700"


def show(label, games):
    rows = [per[g] for g in games]
    if not rows:
        return
    a = np.asarray([[r[0], r[1], r[2], r[3], r[4], r[5]] for r in rows], dtype=float)
    own, theirs = a[:, 0].sum() / a[:, 1].sum(), a[:, 3].sum() / a[:, 4].sum()
    rng = np.random.default_rng(5)
    nets = []
    for _ in range(2000):
        pick = rng.integers(0, len(a), len(a))
        b = a[pick]
        nets.append(b[:, 3].sum() / b[:, 4].sum() - b[:, 0].sum() / b[:, 1].sum())
    lo, hi = np.percentile(nets, [2.5, 97.5])
    print(f"  {label:26s} {len(rows):4d} games | own {own:6.2%} | theirs {theirs:6.2%} | net {theirs - own:+6.2%} ({lo:+.2%}..{hi:+.2%})"
          f" | large /1000: own {1000 * a[:, 2].sum() / a[:, 1].sum():5.1f}, theirs {1000 * a[:, 5].sum() / a[:, 4].sum():5.1f}"
          f" | opponents {np.mean([rating.get(r[6], 0) for r in rows]):5.0f}")


print("result field sample:", sorted({r[8] for r in per.values()})[:6])
v11 = [g for g, r in per.items() if r[7] == 11]
v12 = sorted((g for g, r in per.items() if r[7] == 12), key=lambda g: order.get(g, -1))
print(len(v11), "v11 games,", len(v12), "v12 games,", sum(g not in order for g in v12), "not in the list")
show("v11", v11)
show("v12", v12)
show("v12 first 114", v12[:114])
show("v12 last 66", v12[114:])
for third in range(3):
    show(f"v12 games {third * 60 + 1}-{third * 60 + 60}", v12[third * 60:third * 60 + 60])
for b in ("<1700", "1700s", "1800s", "1900s", "2000+"):
    for label, games in (("v11", v11), ("v12 first 114", v12[:114]), ("v12 last 66", v12[114:])):
        show(f"{b} {label}", [g for g in games if band(rating.get(per[g][6], 0)) == b])
