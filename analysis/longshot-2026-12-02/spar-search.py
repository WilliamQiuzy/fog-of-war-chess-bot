#!/usr/bin/env python3
"""How the bots searched in a sparring run: from the `search` summary spar.py writes into each replay.

    python spar-search.py MATCH_DIR [...]

Per run: games, A's score so far, and the medians over games of A's decisions, depth, how many
decisions the hidden-information solve took part in, its particles, reply nodes and milliseconds;
the partner's depth; fallbacks.  One-off analysis script.
"""
import glob
import json
import statistics
import sys

for folder in sys.argv[1:]:
    rows, points = [], 0.0
    for path in glob.glob(f"{folder}/pair*.json"):
        g = json.load(open(path))
        a = "white" if g["white"] == "A" else "black"
        b = "black" if a == "white" else "white"
        points += 0.5 if g["result"] == "1/2-1/2" else float((g["result"] == "1-0") == (a == "white"))
        if "search" in g:
            rows.append((g["search"][a], g["search"][b], g["fallbacks"][a], len(g["frames"]) - 1))
    if not rows:
        print(folder, "no games with a search summary yet")
        continue

    def med(key, who):
        values = [r[who][key] for r in rows if r[who][key] is not None]
        return statistics.median(values) if values else None

    print(f"{folder.rstrip('/').split('/')[-1]}: {len(rows)} games, A {points / len(rows):.1%} | A: decisions {med('decisions', 0)}, depth {med('depth', 0)}, "
          f"solve in {med('solved', 0)} of them on {med('solve_particles', 0)} particles, {med('solve_nodes', 0)} reply nodes, {med('solve_ms', 0)} ms"
          f" | partner depth {med('depth', 1)} | A fallbacks {sum(r[2] for r in rows)} | plies {statistics.median(r[3] for r in rows)}")
