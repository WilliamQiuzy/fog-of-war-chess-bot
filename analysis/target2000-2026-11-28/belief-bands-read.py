#!/usr/bin/env python3
"""Read belief-bands.py's output: how well the belief holds the truth, by material band.

    python belief-bands-read.py OUT.jsonl
"""
import json
import statistics
import sys
from collections import defaultdict

rows = [json.loads(line) for line in open(sys.argv[1])]
by = defaultdict(list)
for row in rows:
    by[row["band"]].append(row)
print(f"{len(rows)} decisions of {len({r['id'] for r in rows})} games")
print("band        decisions  ply (median) | particles: median, share with 10 or fewer, with 1 | truth missing | truth weight: median, below 1% (missing included) |"
      " their unseen queen: weight on its true square (median), below 10% | unseen rooks: the same")
for name in ("behind 2+", "level", "ahead 2+"):
    s = by[name]
    if not s:
        continue
    n = len(s)
    parts = [r["particles"] for r in s]
    queens = [held for r in s for seen, held in r["heavy"].get("queen", []) if not seen]
    rooks = [held for r in s for seen, held in r["heavy"].get("rook", []) if not seen]
    print(f"{name:10s} {n:8d}     {statistics.median(r['ply'] for r in s):4.0f}      |   {statistics.median(parts):7.0f}   {sum(p <= 10 for p in parts) / n:5.1%}   {sum(p == 1 for p in parts) / n:5.1%}"
          f"            |   {sum(r['truth'] <= 0 for r in s) / n:5.1%}      |   {statistics.median(r['truth'] for r in s):.4f}   {sum(r['truth'] < 0.01 for r in s) / n:5.1%}"
          f"                              |   {statistics.median(queens) if queens else float('nan'):.3f}   {sum(q < 0.1 for q in queens) / max(len(queens), 1):5.1%}  ({len(queens)})"
          f"         |   {statistics.median(rooks) if rooks else float('nan'):.3f}   {sum(q < 0.1 for q in rooks) / max(len(rooks), 1):5.1%}  ({len(rooks)})")
print("\ntruth missing by the size of the belief (all bands):")
for low, high in ((1, 1), (2, 10), (11, 100), (101, 1000), (1001, 10000), (10001, 10 ** 9)):
    s = [r for r in rows if low <= r["particles"] <= high]
    if s:
        print(f"  {low:6d}-{min(high, 99999):<6d} particles: {len(s):5d} decisions, truth missing {sum(r['truth'] <= 0 for r in s) / len(s):5.1%}, "
              f"ahead in {sum(r['band'] == 'ahead 2+' for r in s) / len(s):5.1%}")
