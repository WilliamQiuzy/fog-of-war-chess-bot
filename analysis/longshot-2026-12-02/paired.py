#!/usr/bin/env python3
"""An arm against the baseline, game by game: same seeds, same opening line, same partner.

    python paired.py BASELINE_DIR ARM_DIR [...]

For every game both runs hold (pairNNNN-aw / -ab): A's points in the arm less A's points in the
baseline.  The error is clustered by opening line (the first four plies of the baseline game),
as match-score.py does for a single run.  Also each run's own score on the games compared.
One-off analysis script.
"""
import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def points(game: dict) -> float:
    if game["result"] == "1/2-1/2":
        return 0.5
    return float((game["result"] == "1-0") == (game["white"] == "A"))


base = Path(sys.argv[1])
for arm in map(Path, sys.argv[2:]):
    lines = defaultdict(list)
    ours = theirs = 0.0
    for path in sorted(arm.glob("pair*.json")):
        other = base / path.name
        if not other.exists():
            continue
        a, b = json.loads(path.read_text()), json.loads(other.read_text())
        key = tuple(frame["move"] for frame in b["frames"][1:5])
        lines[key].append(points(a) - points(b))
        ours += points(a)
        theirs += points(b)
    n = sum(len(v) for v in lines.values())
    if n == 0:
        print(arm.name, "no games in common")
        continue
    mean = sum(sum(v) for v in lines.values()) / n
    groups = len(lines)
    spread = sum(sum(d - mean for d in v) ** 2 for v in lines.values())
    error = math.sqrt(groups / max(groups - 1, 1) * spread) / n
    print(f"{arm.name}: {n} games in {groups} lines | arm {ours / n:.1%}, baseline {theirs / n:.1%} | difference {mean:+.1%} +- {error:.1%}")
