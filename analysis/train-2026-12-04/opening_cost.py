"""Our regret on the true board in our first eight moves, by colour, version and move.  Scratch.

    python opening_cost.py DATA_DIR
"""
import json, sys
from collections import defaultdict
from pathlib import Path
import chess
import numpy as np
ME = "<team-player-id>"
folder = Path(sys.argv[1])
us = json.loads((folder / "teams.json").read_text())[ME]
STEPS, UNKNOWN = 250, 255
tot = defaultdict(lambda: [0, 0.0, 0, 0])      # (version, colour, uci) -> moves, regret, large, games
per_game = defaultdict(lambda: [0.0, 0])        # (version, colour, game) -> regret in the first eight own moves, large errors
for path in sorted(folder.glob("ds-*.npz")):
    with np.load(path, allow_pickle=True) as d:
        flat, truth, ptr = d["legal_flat"].astype(np.int64), d["legal_truth"].astype(np.int64), d["legal_ptr"].astype(np.int64)
        n = len(ptr) - 1
        owner = np.repeat(np.arange(n), np.diff(ptr))
        known = truth != UNKNOWN
        best = np.full(n, -1, dtype=np.int64); np.maximum.at(best, owner[known], truth[known])
        hit = flat == (d["move_from"].astype(np.int64) * 64 + d["move_to"].astype(np.int64))[owner]
        played = np.full(n, UNKNOWN, dtype=np.int64); played[owner[hit]] = truth[hit]
        for i in np.flatnonzero((d["team"] == us) & (d["ply"] < 16) & (best >= 0) & (played != UNKNOWN)):
            white = bool(d["color"][i])
            a, b = int(d["move_from"][i]), int(d["move_to"][i])
            if not white:                                      # the shards hold Black mirrored
                a, b = chess.square_mirror(a), chess.square_mirror(b)
            uci = chess.square_name(a) + chess.square_name(b)
            regret = (best[i] - played[i]) / STEPS
            key = (int(d["version"][i]), "W" if white else "B", uci)
            tot[key][0] += 1; tot[key][1] += regret; tot[key][2] += regret >= 0.15
            g = (int(d["version"][i]), "W" if white else "B", int(d["game"][i]))
            per_game[g][0] += regret; per_game[g][1] += regret >= 0.15
for version in (11, 12):
    for colour in ("W", "B"):
        games = [v for k, v in per_game.items() if k[0] == version and k[1] == colour]
        print(f"v{version} {colour}: {len(games)} games | regret in our first eight moves, a game: {np.mean([g[0] for g in games]):.3f}"
              f" | large errors a game {np.mean([g[1] for g in games]):.3f} | games with one {np.mean([g[1] > 0 for g in games]):.0%}")
        rows = sorted(((k[2], v) for k, v in tot.items() if k[0] == version and k[1] == colour), key=lambda item: -item[1][1])[:7]
        for uci, (moves, regret, large, _) in rows:
            print(f"     {uci}: played {moves:3d}, regret summed {regret:5.2f} (a game of this colour {regret / len(games):.3f}), large {large}")
