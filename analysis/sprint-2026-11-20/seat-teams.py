"""Avoidable piece losses per 1000 moves by seat team, for several seat-detail outputs side by side (all positions and level material)."""
import json, sys
from collections import defaultdict
from pathlib import Path
VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
lose = lambda pair, best: (not pair[0]) and pair[1] <= -300 and best >= -100
tables = []
for name in sys.argv[1:]:
    rows = json.loads(Path(name).read_text())["rows"]
    acc = defaultdict(lambda: [0, 0, 0, 0, 0, 0])
    for r in rows:
        board, turn = r["fen"].split()[0], r["fen"].split()[1]
        bal = sum(VALUE[c.lower()] * (1 if c.isupper() == (turn == "w") else -1) for c in board if c.isalpha())
        a = acc[r["team"]]
        a[0] += 1; a[1] += lose(r["theirs"], r["best"]); a[2] += lose(r["ours"], r["best"])
        if -1 <= bal <= 1:
            a[3] += 1; a[4] += lose(r["theirs"], r["best"]); a[5] += lose(r["ours"], r["best"])
    tables.append(acc)
labels = [Path(n).stem.replace("seat-detail-", "") for n in sys.argv[1:]]
print(f"{'seat of':20s} {'moves':>6s} | all positions: team itself, " + ", ".join(labels) + " | level material: team itself, " + ", ".join(labels))
for team in sorted(tables[0]):
    a = tables[0][team]
    print(f"{team[:20]:20s} {a[0]:6d} | {1000 * a[1] / a[0]:6.1f} " + " ".join(f"{1000 * t[team][2] / t[team][0]:6.1f}" for t in tables) +
          f" | {1000 * a[4] / max(1, a[3]):6.1f} " + " ".join(f"{1000 * t[team][5] / max(1, t[team][3]):6.1f}" for t in tables))
