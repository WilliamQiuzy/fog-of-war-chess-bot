"""seat-detail's positions split by whether the true position was among the particles when the bot chose: how often,
by belief size, and how the bot's moves fare in each case (pieces and king lost per 1000 moves, at level material and overall).
    python seat-held.py seat-detail-X.json ...
"""
import json, sys
from pathlib import Path
VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
lose = lambda pair, best: (not pair[0]) and pair[1] <= -300 and best >= -100
for name in sys.argv[1:]:
    rows = json.loads(Path(name).read_text())["rows"]
    if "held" not in rows[0]:
        print(name, "has no record of it"); continue
    print(name)
    for label, keep in (("level material", lambda b: -1 <= b <= 1), ("all", lambda b: True)):
        for held in (True, False):
            for low, high in ((0, 200), (200, 2000), (2000, 10 ** 9), (0, 10 ** 9)):
                g = []
                for r in rows:
                    board, turn = r["fen"].split()[0], r["fen"].split()[1]
                    bal = sum(VALUE[c.lower()] * (1 if c.isupper() == (turn == "w") else -1) for c in board if c.isalpha())
                    if keep(bal) and r["held"] == held and low <= (r["stats"].get("particles") or 0) < high:
                        g.append(r)
                if g:
                    n = len(g)
                    print(f"  {label:14s} truth {'held' if held else 'GONE'} | belief {low:5d}-{min(high, 99999):5d}: {n:6d} moves | piece lost avoidably {1000 * sum(lose(r['ours'], r['best']) for r in g) / n:6.1f} (teams {1000 * sum(lose(r['theirs'], r['best']) for r in g) / n:6.1f}) | king {1000 * sum(r['ours'][0] for r in g) / n:6.1f} ({1000 * sum(r['theirs'][0] for r in g) / n:6.1f})")
