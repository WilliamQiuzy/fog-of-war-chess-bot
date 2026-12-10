"""A team's playing profile from its archived games: time per move, openings, game length, how games end.
    python profile.py FILE.jsonl [MIN_VERSION]
One-off analysis script, not repository code.
"""
import collections, json, statistics as st, sys
from pathlib import Path

rating = {k: v[1] for k, v in json.loads((Path.home() / "fow-sprint/runs/analysis/scratchpad-2026-11-21/active.json").read_text()).items()}
least = int(sys.argv[2]) if len(sys.argv) > 2 else 0
games = [json.loads(line) for line in open(sys.argv[1])]
games = [g for g in games if g[g["side"] + "Version"] >= least and g["tc"] == [180.0, 2.0]]
team = games[0][games[0]["side"]]
print(f"{team}: {len(games)} games at 180+2, versions {sorted({g[g['side'] + 'Version'] for g in games})}")
times_by_move = collections.defaultdict(list)
first = collections.Counter()
plies, results, reasons = [], collections.Counter(), collections.Counter()
left = []
band = collections.defaultdict(lambda: [0.0, 0])
for g in games:
    white = g["side"] == "white"
    me = 0 if white else 1
    clocks, moves = g["clocks"], g["moves"]
    for t in range(me, len(moves), 2):
        if t + 1 < len(clocks):
            used = clocks[t][me] + 2.0 - clocks[t + 1][me]
            times_by_move[min(t // 2, 60) // 10].append(used)
    if len(moves) > 3:
        first[" ".join(moves[me:6:2])] += 1
    plies.append(len(moves))
    points = 0.5 if g["result"] == "1/2-1/2" else float((g["result"] == "1-0") == white)
    results[points] += 1
    reasons[(points, g["reason"])] += 1
    if clocks:
        left.append(clocks[-1][me])
    other = g["black"] if white else g["white"]
    r = rating.get(other)
    if r is not None:
        b = "2000+" if r >= 2000 else "1900-1999" if r >= 1900 else "1800-1899" if r >= 1800 else "below 1800"
        band[b][0] += points; band[b][1] += 1
n = len(games)
print(f"  score {sum(k * v for k, v in results.items()) / n:.1%} (+{results[1.0]} ={results[0.5]} -{results[0.0]}), by opponent rating now: " +
      ", ".join(f"{b} {p / m:.0%} of {m}" for b, (p, m) in sorted(band.items())))
print(f"  plies: median {st.median(plies):.0f}, mean {st.mean(plies):.0f}; clock left at the end: median {st.median(left):.0f} s")
for bucket in sorted(times_by_move):
    v = sorted(times_by_move[bucket])
    q = lambda p: v[int(p * (len(v) - 1))]
    print(f"  moves {bucket * 10 + 1}-{bucket * 10 + 10}{'+' if bucket == 6 else ''}: seconds mean {st.mean(v):.2f}, p10 {q(0.1):.2f}, median {q(0.5):.2f}, p90 {q(0.9):.2f}, max {v[-1]:.1f}")
print("  first three own moves:", first.most_common(6))
print("  endings:", [(f"{'win' if p == 1 else 'loss' if p == 0 else 'draw'} {r}", c) for (p, r), c in reasons.most_common(8)])
