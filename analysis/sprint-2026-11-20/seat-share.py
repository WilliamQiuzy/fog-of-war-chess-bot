"""seat-detail's positions at level material by the weight the search had on the true position when the bot chose:
how many moves, and how often a piece is then lost avoidably.  Where do the remaining losses come from?
    python seat-share.py seat-detail-X.json ...
"""
import json, sys
from pathlib import Path
VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
lose = lambda pair, best: (not pair[0]) and pair[1] <= -300 and best >= -100
EDGES = ((-1, 0), (0, 0.001), (0.001, 0.01), (0.01, 0.05), (0.05, 0.2), (0.2, 0.6), (0.6, 1.01))
for name in sys.argv[1:]:
    rows = json.loads(Path(name).read_text())["rows"]
    if "share" not in rows[0]:
        print(name, "has no record of it"); continue
    level = []
    for r in rows:
        board, turn = r["fen"].split()[0], r["fen"].split()[1]
        bal = sum(VALUE[c.lower()] * (1 if c.isupper() == (turn == "w") else -1) for c in board if c.isalpha())
        if -1 <= bal <= 1:
            level.append(r)
    events = sum(lose(r["ours"], r["best"]) for r in level)
    print(f"{name}: {len(level)} moves at level material, {events} avoidable piece losses ({1000 * events / len(level):.1f} per 1000)")
    for low, high in EDGES:
        g = [r for r in level if low < r["share"] <= high] if low >= 0 else [r for r in level if r["share"] <= 0]
        if g:
            lost = sum(lose(r["ours"], r["best"]) for r in g)
            label = "gone" if low < 0 else f"{low:.3f}-{min(high, 1):.3f}"
            print(f"   weight on the truth {label:12s} {len(g):6d} moves ({len(g) / len(level):5.1%}) | {lost:4d} losses ({lost / max(1, events):5.1%} of them) | {1000 * lost / len(g):6.1f} per 1000")
