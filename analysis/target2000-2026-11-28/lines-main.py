#!/usr/bin/env python3
"""Main match by White's first two moves: Black's score per arm, and Black's commonest first four moves per arm."""
import json, math, statistics, sys
from collections import Counter, defaultdict
from pathlib import Path

folder = Path(sys.argv[1]).expanduser()
groups = defaultdict(lambda: {True: [], False: []})
openings = defaultdict(lambda: {True: Counter(), False: Counter()})
for path in sorted(folder.glob("pair*.json")):
    replay = json.loads(path.read_text())
    moves = [frame["move"] for frame in replay["frames"][1:]]
    if len(moves) < 8:
        continue
    a_white = path.stem.endswith("-aw")
    score = 0.5 if replay["result"] == "1/2-1/2" else float(replay["result"] == "0-1")
    key = f"{moves[0]} {moves[2]}"
    groups[key][a_white].append(score)
    openings[key][a_white][" ".join(moves[1:8:2])] += 1
rows = []
for key, arms in groups.items():
    if min(len(arms[True]), len(arms[False])) < 8:
        continue
    gap = statistics.fmean(arms[False]) - statistics.fmean(arms[True])
    error = math.hypot(*(statistics.stdev(arms[a]) / math.sqrt(len(arms[a])) for a in (True, False)))
    rows.append((gap, error, key, arms))
print(f"{len(groups)} lines, {len(rows)} with 8+ games per arm")
for gap, error, key, arms in sorted(rows):
    print(f"{key:12s} set-up {statistics.fmean(arms[False]):5.1%} of {len(arms[False]):3d} | as it is {statistics.fmean(arms[True]):5.1%} of {len(arms[True]):3d} | {gap:+6.1%} +- {error:.1%}")
    for a_white, name in ((False, "set-up  "), (True, "as it is")):
        common = ", ".join(f"{line} x{count}" for line, count in openings[key][a_white].most_common(3))
        print(f"      {name}: {common}")
