#!/usr/bin/env python3
"""What would a better belief be worth to v12's adviser?  An upper-bound simulation on the test decisions.

    PYTHONPATH=~/fow-sprint/repo python belief_worth.py E1Y_DIR

For every decision of e1y.py the adviser's rows are kept (the 16 heaviest particles: weight, {candidate: value})
and so are the judge's values of the same candidates on the TRUE board.  Here the true position is given more
weight than our belief gave it -- its weight t raised by K nats (t' = t e^K / (1 - t + t e^K)), or lifted to a
floor -- the other particles scaled down to make room, and the adviser's own rule (risk-averse average,
aversion 3, margin 0.03) chooses again among the same candidates.  The truth's row is the judge's (Stockfish
depth 10; the adviser's engine has 5000 nodes), so this is what the adviser stage could gain AT MOST from a
belief that much better; the search's candidates stay as they were.  One-off analysis script.
"""
from __future__ import annotations

import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from sprint.bot.engine_adviser import weighted_values
from sprint.bot.search_bot import overrule

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "enginebelief-2026-12-03"))
from e1y_read import interval, load, loss  # noqa: E402

CALL, PARTICLES, AVERSION, MARGIN, LARGE = "c", 16, 3.0, 0.03, 0.15


def choose(row: dict, lift) -> str:
    asked = row["calls"].get(CALL)
    if asked is None:
        return row["pick"]
    rows = [(w, v) for w, v in asked["rows"][:PARTICLES]]
    t = min(max(row["truth"], 0.0), 1.0)
    new = lift(t)
    if new > t:
        truth_row = {m: row["judged"][m][0] for m in asked["cands"] if row["judged"].get(m) is not None and row["judged"][m][0] is not None}
        if len(truth_row) == len(asked["cands"]):
            keep = (1.0 - new) / max(1.0 - t, 1e-9)
            rows = [(w * keep, v) for w, v in rows] + [(new - t * keep, truth_row)]
    return overrule(row["pick"], asked["cands"], weighted_values(rows, AVERSION), MARGIN)[0]


def main() -> None:
    rows = [r for r in load(Path(sys.argv[1])) if r["mat"] >= -1]
    rng = np.random.default_rng(5)
    base = [choose(r, lambda t: t) for r in rows]
    print(f"{len(rows)} decisions (ahead 2+ and level); the truth's weight in our belief: median {np.median([r['truth'] for r in rows]):.3f},"
          f" mean log {np.mean([math.log(max(r['truth'], 1e-6)) for r in rows]):.2f}")
    lifts = [("as it is (v12)", lambda t: t)]
    lifts += [(f"+{k} nats", (lambda k: lambda t: t * math.exp(k) / (1.0 - t + t * math.exp(k)))(k)) for k in (0.5, 1.0, 2.0, 3.0)]
    lifts += [(f"at least {int(100 * f)}%", (lambda f: lambda t: max(t, f))(f)) for f in (0.01, 0.05, 0.10, 0.30, 0.50)]
    print(f"  {'the truth gets':16s} | changes | loss a move | against v12 (95%)        | large errors (v12 {sum(1 for r, m in zip(rows, base) if (loss(r, m) or 0) >= LARGE)}): fixed, new, net")
    for name, lift in lifts:
        moves = [choose(r, lift) for r in rows]
        pairs = [(loss(r, m), loss(r, b), r) for r, m, b in zip(rows, moves, base)]
        pairs = [(a, b, r) for a, b, r in pairs if a is not None and b is not None]
        by_game = defaultdict(list)
        for a, b, r in pairs:
            by_game[r["id"]].append(a - b)
        low, high = interval(by_game, rng)
        mean, was = sum(a for a, _, _ in pairs) / len(pairs), sum(b for _, b, _ in pairs) / len(pairs)
        fixed, new = sum(b >= LARGE > a for a, b, _ in pairs), sum(a >= LARGE > b for a, b, _ in pairs)
        large = sum(b >= LARGE for _, b, _ in pairs)
        print(f"  {name:16s} | {sum(m != b for m, b in zip(moves, base)) / len(rows):6.1%}  | {100 * mean:5.2f}%      | {100 * (mean - was):+.2f}% ({100 * low:+.2f}..{100 * high:+.2f})"
              f"   | {fixed:4d} {new:4d}  net {fixed - new:+4d} = {(fixed - new) / max(large, 1):+.0%}")
    print("\nfor scale: the search's own pick loses"
          f" {100 * np.mean([x for x in (loss(r, r['pick']) for r in rows) if x is not None]):.2f}% a move on these decisions")


if __name__ == "__main__":
    main()
