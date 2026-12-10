"""Read sfjudge.py output: per-side move quality by an independent full-information judge (Stockfish).

loss of a move = win-probability(before, mover's view) - win-probability(after, mover's view), lichess curve;
capped centipawn loss as a second measure.  A move that ends the game by leaving the own king to be taken has no
"after" score and is counted apart ("king").
Usage: python sfjudge_read.py own FILE.jsonl      (our ladder games: us against the opponents in the same games)
       python sfjudge_read.py teams FILE.jsonl    (archive sample: one row per team)
"""
from __future__ import annotations

import json
import math
import random
import sys
from collections import defaultdict


def wp(cp: float) -> float:
    cp = max(-1500.0, min(1500.0, cp))
    return 1.0 / (1.0 + math.exp(-0.00368208 * cp))


def clip(cp: float) -> float:
    return max(-1000.0, min(1000.0, cp))


def rows_of(game):
    """Yield one dict per judged move: side (True = white), ply, loss (win prob), cpl, top1, mat (mover's view), cp."""
    cps, bests, mats, moves = game['cp'], game['best'], game['mat'], game['moves']
    n = len(moves)
    for i in range(n):
        white = i % 2 == 0
        before = cps[i]
        if before is None:
            continue
        mat = mats[i] if white else -mats[i]
        last = i == n - 1
        after = cps[i + 1] if i + 1 < n else None
        if after is None:
            if last and game['reason'] == 'King capturable':
                yield dict(white=white, ply=i, king=True, mat=mat, cp=before, top1=moves[i] == bests[i], loss=wp(before), cpl=None)
            continue
        loss = wp(before) - (1.0 - wp(after))
        cpl = max(0.0, clip(before) + clip(after))
        yield dict(white=white, ply=i, king=False, mat=mat, cp=before, top1=moves[i] == bests[i], loss=max(0.0, loss), cpl=cpl)


def band(mat: int) -> str:
    if mat <= -5:
        return 'behind 5+'
    if mat <= -2:
        return 'behind 2-4'
    if mat <= 1:
        return 'level'
    if mat <= 4:
        return 'ahead 2-4'
    return 'ahead 5+'


BANDS = ['behind 5+', 'behind 2-4', 'level', 'ahead 2-4', 'ahead 5+']


class Acc:
    def __init__(self):
        self.n = 0; self.loss = 0.0; self.cpl = 0.0; self.ncpl = 0; self.top1 = 0; self.big = 0; self.huge = 0; self.king = 0
        self.per_game = defaultdict(lambda: [0, 0.0])

    def add(self, r, gid):
        self.n += 1
        self.loss += r['loss']
        self.top1 += bool(r['top1'])
        if r['king']:
            self.king += 1
        else:
            self.cpl += r['cpl']; self.ncpl += 1
        self.big += r['loss'] >= 0.10
        self.huge += r['loss'] >= 0.25
        pg = self.per_game[gid]; pg[0] += 1; pg[1] += r['loss']

    def line(self):
        if not self.n:
            return 'n=0'
        return (f"n={self.n:6d} wp-loss {100 * self.loss / self.n:5.2f}%  cpl {self.cpl / max(1, self.ncpl):6.1f}  top1 {100 * self.top1 / self.n:4.1f}%  "
                f"loss>=10%: {1000 * self.big / self.n:5.1f}/1000  >=25%: {1000 * self.huge / self.n:5.1f}/1000  king {1000 * self.king / self.n:4.1f}/1000")

    def boot(self, other, reps=400, seed=3):
        """Bootstrap by game of (self mean loss - other mean loss)."""
        rng = random.Random(seed)
        ids = sorted(set(self.per_game) | set(other.per_game))
        diffs = []
        for _ in range(reps):
            a_n = a_s = b_n = b_s = 0.0
            for _ in ids:
                g = ids[rng.randrange(len(ids))]
                if g in self.per_game:
                    a_n += self.per_game[g][0]; a_s += self.per_game[g][1]
                if g in other.per_game:
                    b_n += other.per_game[g][0]; b_s += other.per_game[g][1]
            if a_n and b_n:
                diffs.append(a_s / a_n - b_s / b_n)
        diffs.sort()
        return diffs[int(0.025 * len(diffs))], diffs[int(0.975 * len(diffs))]


def main():
    mode, path = sys.argv[1], sys.argv[2]
    games = [json.loads(line) for line in open(path)]
    print(len(games), 'games')
    if mode == 'own':
        for label, keep in (('all', lambda g: True), ('opp 1850-1949', lambda g: 1850 <= g['opp_rating'] < 1950),
                            ('opp 1950-2049', lambda g: 1950 <= g['opp_rating'] < 2050), ('opp 2050+', lambda g: g['opp_rating'] >= 2050)):
            sel = [g for g in games if keep(g)]
            print(f"\n=== {label}: {len(sel)} games")
            us = defaultdict(Acc); them = defaultdict(Acc)
            for g in sel:
                for r in rows_of(g):
                    ours = r['white'] == g['we_white']
                    for key in ('ALL', band(r['mat']), 'ply 0-19' if r['ply'] < 20 else 'ply 20-59' if r['ply'] < 60 else 'ply 60+'):
                        (us if ours else them)[key].add(r, g['id'])
            for key in ['ALL'] + BANDS + ['ply 0-19', 'ply 20-59', 'ply 60+']:
                lo, hi = us[key].boot(them[key])
                print(f"{key:11s} US   {us[key].line()}")
                print(f"{'':11s} THEM {them[key].line()}   diff wp-loss (us-them) 95%: {100 * lo:+.2f}..{100 * hi:+.2f}")
    else:
        teams = defaultdict(lambda: defaultdict(Acc))
        for g in games:
            for r in rows_of(g):
                name = g['white'] if r['white'] else g['black']
                for key in ('ALL', band(r['mat']), 'ply 0-19' if r['ply'] < 20 else 'ply 20-59' if r['ply'] < 60 else 'ply 60+'):
                    teams[name][key].add(r, g['id'])
        order = sorted(teams, key=lambda t: teams[t]['ALL'].loss / max(1, teams[t]['ALL'].n))
        for key in ['ALL'] + BANDS + ['ply 0-19', 'ply 20-59', 'ply 60+']:
            print(f"\n--- {key}")
            for t in order:
                if teams[t]['ALL'].n >= 800:
                    print(f"{t[:22]:22s} {teams[t][key].line()}")


if __name__ == '__main__':
    main()
