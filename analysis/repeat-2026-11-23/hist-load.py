"""Shared loader for the hist-build.py shards: one flat table of decisions with the mover's and the
opponent's team and version, plus the per-game arrays.  One-off analysis code."""
import glob, json
from pathlib import Path

import numpy as np

ROOT = Path.home() / "fow-sprint"
BANDS = (("ply<8", 0, 8), ("8-19", 8, 20), ("20-39", 20, 40), ("40-59", 40, 60), ("60+", 60, 10 ** 6))


def ratings(snapshot="20261119T2223Z"):
    lb = json.load(open(ROOT / f"data/leaderboard-{snapshot}.json"))
    rows = [v for v in lb.values() if isinstance(v, list)][0]
    return {(r.get("name") or r.get("teamName")): r["rating"] for r in rows if r.get("rating") is not None}


def load(folder):
    """Returns (decisions, games, teams): decisions and games are dicts of arrays, teams the list of names."""
    parts = sorted(glob.glob(str(Path(folder) / "part-*.npz")))
    dec = {k: [] for k in ("game", "ply", "key", "move")}
    games = {k: [] for k in ("id", "created", "white", "black", "white_version", "black_version", "result", "plies", "reason")}
    offset = 0
    for path in parts:
        with np.load(path) as d:
            dec["game"].append(d["game"].astype(np.int64) + offset)
            for k in ("ply", "key", "move"):
                dec[k].append(d[k])
            for k in games:
                games[k].append(d[k])
            offset += len(d["id"])
    dec = {k: np.concatenate(v) for k, v in dec.items()}
    games = {k: np.concatenate(v) for k, v in games.items()}
    teams = sorted(set(games["white"].tolist()) | set(games["black"].tolist()))
    number = {name: i for i, name in enumerate(teams)}
    white_team = np.asarray([number[n] for n in games["white"].tolist()], dtype=np.int64)
    black_team = np.asarray([number[n] for n in games["black"].tolist()], dtype=np.int64)
    games["white_team"], games["black_team"] = white_team, black_team
    white_moves = dec["ply"] % 2 == 0
    g = dec["game"]
    dec["white"] = white_moves
    dec["team"] = np.where(white_moves, white_team[g], black_team[g])
    dec["version"] = np.where(white_moves, games["white_version"][g], games["black_version"][g]).astype(np.int64)
    dec["opp_team"] = np.where(white_moves, black_team[g], white_team[g])
    dec["opp_version"] = np.where(white_moves, games["black_version"][g], games["white_version"][g]).astype(np.int64)
    # the mover's result: 1 win, 0.5 draw, 0 loss
    dec["score"] = np.where(white_moves, games["result"][g], 2 - games["result"][g]) / 2.0
    return dec, games, teams


def band_of(ply):
    out = np.zeros(len(ply), dtype=np.int64)
    for i, (_, low, high) in enumerate(BANDS):
        out[(ply >= low) & (ply < high)] = i
    return out
