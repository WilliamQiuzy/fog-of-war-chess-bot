"""Reads regret.py files: for the team and for its opponents, at level material, the regret per decision on the
true board, how much of it comes in large pieces, when, and in what kind of move.
    python regret-read.py FILE.jsonl [FILE.jsonl ...]
One-off analysis code."""
import json, sys
from collections import defaultdict

KINDS = ("no man lost", "walk-in", "left attacked", "other")
STATUS = {-1: "-", 0: "in view", 1: "remembered", 2: "at home", 3: "secret"}


def read(path):
    games = [json.loads(line) for line in open(path)]
    out = {}
    for who in (1, 0):
        rows = [r for g in games for r in g["rows"] if r[1] == who and abs(r[2]) <= 2]
        n = max(1, len(rows))
        big = [r for r in rows if r[3] >= 0.3]
        mid = [r for r in rows if 0.1 <= r[3] < 0.3]
        label = games[0]["team"] if who else "its opponents"
        print(f"   {label:16s} {len(rows):6d} level decisions: regret {sum(r[3] for r in rows) / n:.4f} a decision "
              f"({sum(r[3] for r in big) / n:.4f} from the {1000 * len(big) / n:.1f} per 1000 that cost 0.3+, {sum(r[3] for r in mid) / n:.4f} from the {1000 * len(mid) / n:.1f} that cost 0.1-0.3, "
              f"{sum(r[3] for r in rows if r[3] < 0.1) / n:.4f} from the rest); value after the move {sum(r[4] for r in rows) / n:+.3f}")
        by_ply = defaultdict(list)
        for r in rows:
            by_ply[min(r[0] // 20, 4)].append(r[3])
        print("      by ply: " + " | ".join(f"{20 * k}+: {sum(v) / len(v):.3f} (n={len(v)})" for k, v in sorted(by_ply.items())))
        cells = defaultdict(lambda: [0, 0.0])
        for r in big:
            key = (KINDS[r[5]], STATUS.get(r[6], "?") if r[5] else "-")
            cells[key][0] += 1; cells[key][1] += r[3]
        print("      the 0.3+ ones per 1000 decisions (count, regret): " + "; ".join(f"{k[0]} / {k[1]}: {1000 * c / n:.1f}, {1000 * s / n:.1f}" for k, (c, s) in sorted(cells.items(), key=lambda kv: -kv[1][1])[:9]))
        out[who] = rows
    return games


for path in sys.argv[1:]:
    print(path.split("/")[-1])
    read(path)
