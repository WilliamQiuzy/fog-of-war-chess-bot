"""Build a table of (information-history hash -> move) for every mover decision in archive games.

One row per decision: key = hash(team, version, colour, full own information history), move id, team-version id,
own move index, game index.  The history is exactly what a bot receives: both observations per ply and its own moves.
Usage: python determinism_build.py <since YYYY-MM-DD> <max plies> <out.npz>
"""
from __future__ import annotations

import glob
import gzip
import json
import sys
import time

import chess
import numpy as np

import fastobs
from sprint.starter_rules import FowBoard

MASK = (1 << 63) - 1


def main() -> None:
    since, max_plies, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    files = sorted(glob.glob('~/fow-sprint/data/replays/compact-*.jsonl.gz'))
    keys, moves, tvs, idxs, gids, clocks = [], [], [], [], [], []
    tv_ids: dict[tuple[str, int, bool], int] = {}
    move_ids: dict[str, int] = {}
    meta = []
    started = time.time()
    n_games = 0
    for fn in files:
        with gzip.open(fn, 'rt') as f:
            for line in f:
                if '"createdAt":"' + since > line[:80] and False:
                    pass
                g = json.loads(line)
                if g['createdAt'][:10] < since:
                    continue
                mv = g['moves']
                if not mv:
                    continue
                gi = len(meta)
                meta.append((g['id'], g['createdAt'], g['white'], g['black'], g['whiteVersion'], g['blackVersion'],
                             g['result'], g['reason'], len(mv)))
                n_games += 1
                b = FowBoard()
                h = {True: hash(('w',)), False: hash(('b',))}
                tv = {}
                for side, name, ver in ((True, g['white'], g['whiteVersion']), (False, g['black'], g['blackVersion'])):
                    k = (name, ver, side)
                    if k not in tv_ids:
                        tv_ids[k] = len(tv_ids)
                    tv[side] = tv_ids[k]
                cl = g.get('clocks') or []
                for ply, m in enumerate(mv[:max_plies]):
                    side = b.turn
                    ow = fastobs.observation_fast(b, True)
                    ob = fastobs.observation_fast(b, False)
                    h[True] = hash((h[True], ow))
                    h[False] = hash((h[False], ob))
                    keys.append(hash((tv[side], h[side])) & MASK)
                    mid = move_ids.get(m)
                    if mid is None:
                        mid = move_ids[m] = len(move_ids)
                    moves.append(mid)
                    tvs.append(tv[side])
                    idxs.append(ply // 2)
                    gids.append(gi)
                    # seconds spent on this move (clock before - clock after + increment is not added in `clocks`)
                    try:
                        spent = cl[ply][0 if side else 1] - cl[ply + 1][0 if side else 1]
                    except (IndexError, TypeError):
                        spent = -1.0
                    clocks.append(spent)
                    h[side] = hash((h[side], m))
                    b.push(chess.Move.from_uci(m))
        if time.time() - started > 540:
            print('time limit, stopping at', fn, file=sys.stderr)
            break
    np.savez_compressed(
        out,
        key=np.array(keys, dtype=np.int64), move=np.array(moves, dtype=np.int32), tv=np.array(tvs, dtype=np.int32),
        idx=np.array(idxs, dtype=np.int16), gid=np.array(gids, dtype=np.int32), spent=np.array(clocks, dtype=np.float32),
        tv_names=np.array([json.dumps(k) for k in tv_ids], dtype=object),
        move_names=np.array(list(move_ids), dtype=object),
        meta=np.array([json.dumps(x) for x in meta], dtype=object),
    )
    print('games', n_games, 'decisions', len(keys), 'seconds', round(time.time() - started, 1))


if __name__ == '__main__':
    main()
