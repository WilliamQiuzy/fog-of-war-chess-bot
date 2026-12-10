"""Games in which we are a piece down by ply 16, by colour and version, with the lines.  Scratch.

    PYTHONPATH=~/fow-sprint/repo:WORK python early_piece.py DATA_DIR LEADERBOARD REPLAYS
"""
import json
import sys
from pathlib import Path

import numpy as np
import top_games as T
from sprint.data.replay_store import _shard_paths, iter_shard_records

folder, board, replays = (Path(arg).expanduser() for arg in sys.argv[1:4])
index = json.loads((folder / "teams.json").read_text())
players = {p["id"]: p for p in json.loads(board.read_text())["players"]}
name = {n: players[k]["name"] for k, n in index.items() if k in players}
us = next(n for n, t in name.items() if t == "Preface")
games = {k: T.digest(g, us) for k, g in T.read(folder).items()}
early = {k: g for k, g in games.items() if g["piece"] < 0 and g["piece_ply"] <= 16}
for version in (11, 12):
    for white in (True, False):
        every = [g for g in games.values() if g["version"] == version and g["white"] == white]
        hit = [g for g in early.values() if g["version"] == version and g["white"] == white]
        score = np.mean([g["points"] for g in hit]) if hit else float("nan")
        print(f"v{version} {'W' if white else 'B'}: a piece down by ply 16 in {len(hit)} of {len(every)} games, score {score:.0%}"
              f" (all {np.mean([g['points'] for g in every]):.0%})")
moves = {}
for shard in list(_shard_paths(replays, "compact"))[-40:]:
    for record in iter_shard_records(shard):
        if record.get("id") in early:
            moves[record["id"]] = record["moves"]


def on_f5(line):
    return "c8f5" in line[:16] and line.index("c8f5") + 1 < len(line) and line[line.index("c8f5") + 1][2:4] == "f5"


for label, white in (("as White", True), ("as Black, not the bishop taken on f5 at once", False)):
    print(f"{label}, a piece down by ply 16:")
    for k, g in sorted(early.items(), key=lambda item: item[1]["piece_ply"]):
        line = moves.get(k, [])
        if g["white"] != white or (not white and on_f5(line)):
            continue
        print(f"  {k} v{g['version']} vs {name.get(g['opp'], '?')[:18]:18s} v{g['opp_version']:<3d} {g['points']:.1f} | piece at {g['piece_ply']:2d} | {' '.join(line[:g['piece_ply'] + 1])}")
