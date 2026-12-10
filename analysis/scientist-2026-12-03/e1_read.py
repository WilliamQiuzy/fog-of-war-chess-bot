"""Read e1_sf_on_belief.py output: the live bot's move against Stockfish-on-our-belief's pick, both judged on the true board.

Usage: python e1_read.py OUT.jsonl
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict


def band(mat):
    return 'ahead 2+' if mat >= 2 else 'level' if mat >= -1 else 'behind'


def size(n):
    return '<=200' if n <= 200 else '201-2000' if n <= 2000 else '2001+'


def loss(row, name):
    after = row.get(name + '_after')
    if after is None:
        return None
    return max(0.0, row['before'] - after)


def summarise(rows, label):
    usable = [r for r in rows if loss(r, 'actual') is not None and loss(r, 'pick') is not None]
    if not usable:
        print(label, 'no rows'); return
    n = len(usable)
    out = []
    for name in ('actual', 'pick', 'averse', 'top1'):
        ls = [loss(r, name) for r in usable if loss(r, name) is not None]
        kings = sum(1 for r in usable if r.get(name + '_king'))
        if not ls:
            continue
        out.append(f"{name:6s} mean wp-loss {100 * sum(ls) / len(ls):5.2f}%  >=0.15: {1000 * sum(l >= 0.15 for l in ls) / len(ls):6.1f}/1000  "
                   f">=0.25: {1000 * sum(l >= 0.25 for l in ls) / len(ls):6.1f}/1000  king lost {1000 * kings / len(ls):5.1f}/1000 (n={len(ls)})")
    same = sum(1 for r in usable if r['pick'] == r['actual']) / n
    # paired bootstrap by game of mean loss difference pick - actual
    by_game = defaultdict(list)
    for r in usable:
        by_game[r['id']].append(loss(r, 'pick') - loss(r, 'actual'))
    ids = sorted(by_game)
    rng = random.Random(5)
    diffs = []
    for _ in range(1000):
        tot = cnt = 0.0
        for _ in ids:
            g = by_game[ids[rng.randrange(len(ids))]]
            tot += sum(g); cnt += len(g)
        diffs.append(tot / cnt)
    diffs.sort()
    # big-error transitions
    fixed = sum(1 for r in usable if loss(r, 'actual') >= 0.15 and loss(r, 'pick') < 0.15)
    kept = sum(1 for r in usable if loss(r, 'actual') >= 0.15 and loss(r, 'pick') >= 0.15)
    new = sum(1 for r in usable if loss(r, 'actual') < 0.15 and loss(r, 'pick') >= 0.15)
    print(f"--- {label}: {n} decisions in {len(ids)} games; pick == played in {100 * same:.0f}%")
    for line in out:
        print('   ', line)
    print(f"    mean wp-loss difference (pick - played): {100 * sum(sum(v) for v in by_game.values()) / n:+.2f}%  95% {100 * diffs[25]:+.2f}..{100 * diffs[974]:+.2f}")
    print(f"    played move's large errors (>=0.15): fixed by the pick {fixed}, kept {kept}; new large errors made by the pick {new}")
    av = [r for r in usable if loss(r, 'averse') is not None]
    if av:
        fixed = sum(1 for r in av if loss(r, 'actual') >= 0.15 and loss(r, 'averse') < 0.15)
        kept = sum(1 for r in av if loss(r, 'actual') >= 0.15 and loss(r, 'averse') >= 0.15)
        new = sum(1 for r in av if loss(r, 'actual') < 0.15 and loss(r, 'averse') >= 0.15)
        d = sum(loss(r, 'averse') - loss(r, 'actual') for r in av) / len(av)
        print(f"    risk-averse aggregate (n={len(av)}): fixed {fixed}, kept {kept}, new {new}; mean wp-loss difference to played {100 * d:+.2f}%")


def main():
    rows = [json.loads(line) for line in open(sys.argv[1])]
    rows = [r for r in rows if 'ply' in r]
    print(len(rows), 'decisions')
    for b in ('ahead 2+', 'level'):
        sel = [r for r in rows if band(r['mat']) == b]
        summarise(sel, b)
        for s in ('<=200', '201-2000', '2001+'):
            summarise([r for r in sel if size(r['particles']) == s], f"{b}, belief {s} particles")
    ahead = [r for r in rows if band(r['mat']) == 'ahead 2+']
    summarise([r for r in ahead if r['opp_rating'] >= 1950], 'ahead 2+, opponents 1950+')
    summarise([r for r in ahead if r['opp_rating'] < 1950], 'ahead 2+, opponents 1850-1949')
    # truth weight at the played move's large errors
    big = [r for r in ahead if loss(r, 'actual') is not None and loss(r, 'actual') >= 0.15]
    if big:
        ws = sorted(r['truth'] for r in big)
        print(f"truth weight in the belief at our large errors when ahead: n={len(ws)} median {ws[len(ws) // 2]:.4f}, below 0.01: {sum(w < 0.01 for w in ws)}, zero: {sum(w == 0 for w in ws)}")
        ok = [r for r in ahead if loss(r, 'actual') is not None and loss(r, 'actual') < 0.05]
        ws = sorted(r['truth'] for r in ok)
        print(f"truth weight at our accurate moves when ahead: n={len(ws)} median {ws[len(ws) // 2]:.4f}")


if __name__ == '__main__':
    main()
