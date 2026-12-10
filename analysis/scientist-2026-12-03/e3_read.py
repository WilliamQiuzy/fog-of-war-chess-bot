"""Read e3_known_board.py output: Stockfish agreement of the live bot on positions it knows.  Usage: python e3_read.py OUT.jsonl"""
from __future__ import annotations

import json
import statistics
import sys


def main():
    rows = [json.loads(line) for line in open(sys.argv[1])]
    print(len(rows), 'decisions with a known board,', len({r['id'] for r in rows}), 'games')

    def report(sel, label, name='played'):
        sel = [r for r in sel if r.get(name + '_rank') is not None]
        if not sel:
            return
        n = len(sel)
        top1 = sum(1 for r in sel if r[name + '_rank'] == 1)
        top3 = sum(1 for r in sel if 1 <= r[name + '_rank'] <= 3)
        illegal = sum(1 for r in sel if r[name + '_rank'] == 0)
        dev = [max(0, min(1000, r[name + '_cp_loss'])) for r in sel if r[name + '_rank'] not in (0, 1) and r.get(name + '_cp_loss') is not None]
        big50 = sum(1 for x in dev if x > 50)
        big100 = sum(1 for x in dev if x > 100)
        big300 = sum(1 for x in dev if x > 300)
        print(f"{label:34s} n={n:4d} top-1 {100 * top1 / n:4.0f}%  top-3 {100 * top3 / n:4.0f}%  when not top-1: median loss {statistics.median(dev) if dev else 0:.0f} cp, mean {statistics.mean(dev) if dev else 0:.0f} cp;"
              f"  >50 cp: {100 * big50 / n:4.1f}%  >100 cp: {100 * big100 / n:4.1f}%  >300 cp: {100 * big300 / n:4.1f}% of decisions; leaves own king in check: {illegal}")

    report(rows, 'all (move really played on the arena)')
    report(rows, 'all (replayed live bot)', 'chosen')
    report([r for r in rows if r['balance'] >= 2], 'ahead 2+ (played)')
    report([r for r in rows if -1 <= r['balance'] <= 1], 'level (played)')
    report([r for r in rows if r['balance'] <= -2], 'behind 2+ (played)')
    report([r for r in rows if r['ply'] < 30], 'ply 9-29 (played)')
    report([r for r in rows if r['ply'] >= 60], 'ply 60+ (played)')
    ds = [r['depth'] for r in rows if r.get('depth')]
    if ds:
        print('search depth of the replayed bot on these: median', statistics.median(ds))


if __name__ == '__main__':
    main()
