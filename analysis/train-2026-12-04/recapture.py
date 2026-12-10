"""After White takes our bishop on f5: what could we do, what did we play, what did we see?  Scratch.

    PYTHONPATH=~/fow-sprint/repo python recapture.py DATA_DIR REPLAYS GAME...
"""
import sys
from pathlib import Path

import chess
import numpy as np
from sprint.data.build_dataset import game_index_for
from sprint.data.replay_store import _shard_paths, iter_shard_records

folder, replays = Path(sys.argv[1]).expanduser(), Path(sys.argv[2]).expanduser()
want = set(sys.argv[3:])
moves = {}
for shard in list(_shard_paths(replays, "compact"))[-40:]:
    for record in iter_shard_records(shard):
        if record.get("id") in want:
            moves[record["id"]] = record["moves"]
OBS = {0: "?", 1: ".", 2: "P", 3: "N", 4: "B", 5: "R", 6: "Q", 7: "K", 8: "p", 9: "n", 10: "b", 11: "r", 12: "q", 13: "k"}
for path in sorted(folder.glob("ds-*.npz")):
    with np.load(path, allow_pickle=True) as d:
        name = {game_index_for(str(g)): str(g) for g in d["g_id"]}
        ptr = d["legal_ptr"].astype(np.int64)
        for number, game in name.items():
            if game not in want:
                continue
            line = moves[game]
            at = line.index("c8f5")
            taken = next(i for i in range(at + 1, len(line)) if line[i][2:4] == "f5")
            row = np.flatnonzero((d["game"] == number) & (d["ply"] == taken + 1))[0]
            flat, truth = d["legal_flat"][ptr[row]:ptr[row + 1]].astype(int), d["legal_truth"][ptr[row]:ptr[row + 1]].astype(int)
            black = not bool(d["color"][row])

            def uci(index):
                a, b = divmod(index, 64)
                if black:
                    a, b = chess.square_mirror(a), chess.square_mirror(b)
                return chess.square_name(a) + chess.square_name(b)

            table = sorted(((truth[i] / 250, uci(flat[i])) for i in range(len(flat)) if truth[i] != 255), reverse=True)
            played = line[taken + 1]
            value = dict((m, v) for v, m in table).get(played)
            latest = d["obs"][row, -1]
            f5 = chess.square_mirror(chess.F5) if black else chess.F5
            print(f"{game}: {' '.join(line[:taken + 1])} | then we played {played} ({value}) | best {table[0][1]} {table[0][0]:.2f}, next {table[1][1]} {table[1][0]:.2f}"
                  f" | takes back on f5: {[(m, v) for v, m in table if m[2:4] == 'f5']} | we see on f5: {OBS.get(int(latest[f5]), latest[f5])!r} | next moves {' '.join(line[taken + 1:taken + 6])}")
