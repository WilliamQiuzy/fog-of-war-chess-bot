"""Read e2_repick.py output: final-choice rules re-picked from the live tables, judged on the true board by Stockfish.

Usage: python e2_read.py OUT.jsonl
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict

RULES = ('played', 'live', 'value', 'fade', 'tie')


def main():
    games = [json.loads(line) for line in open(sys.argv[1])]
    rows = [(g['id'], r) for g in games for r in g['rows']]
    print(len(games), 'games', len(rows), 'decisions')

    def report(sel, label):
        if not sel:
            return
        n = len(sel)
        print(f"--- {label}: {n} decisions")
        for rule in RULES:
            losses = [max(0.0, r['before'] - r[rule + '_after']) for _, r in sel]
            kings = sum(1 for _, r in sel if r[rule + '_king'])
            differs = sum(1 for _, r in sel if r.get(rule, r['played']) != r['live']) if rule != 'played' else sum(1 for _, r in sel if r['played'] != r['live'])
            print(f"   {rule:7s} mean wp-loss {100 * sum(losses) / n:5.2f}%  >=0.15: {1000 * sum(l >= 0.15 for l in losses) / n:6.1f}/1000  "
                  f">=0.25: {1000 * sum(l >= 0.25 for l in losses) / n:6.1f}/1000  king {1000 * kings / n:5.1f}/1000  differs from live in {100 * differs / n:4.1f}%")
        for rule in ('value', 'fade', 'tie'):
            by_game = defaultdict(list)
            for gid, r in sel:
                by_game[gid].append(r[rule + '_after'] - r['live_after'])
            ids = sorted(by_game)
            rng = random.Random(9)
            diffs = []
            for _ in range(1000):
                tot = cnt = 0.0
                for _ in ids:
                    v = by_game[ids[rng.randrange(len(ids))]]
                    tot += sum(v); cnt += len(v)
                diffs.append(tot / cnt)
            diffs.sort()
            mean = sum(sum(v) for v in by_game.values()) / n
            print(f"   {rule} - live: mean win-probability after the move {100 * mean:+.2f}%  95% {100 * diffs[25]:+.2f}..{100 * diffs[974]:+.2f}")

    report(rows, 'all')
    report([x for x in rows if 2 <= x[1]['balance'] <= 4], 'ahead 2-4')
    report([x for x in rows if x[1]['balance'] >= 5], 'ahead 5+')
    report([x for x in rows if x[1]['best_v'] >= 0.9], 'bot value >= 0.9')
    report([x for x in rows if x[1]['best_v'] < 0.9], 'bot value < 0.9')
    vs = sorted(r['best_v'] for _, r in rows)
    if vs:
        print('bot value of its best allowed move, quartiles:', vs[len(vs) // 4], vs[len(vs) // 2], vs[3 * len(vs) // 4])


if __name__ == '__main__':
    main()
