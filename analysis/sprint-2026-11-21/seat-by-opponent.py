"""seat-detail rows split by how strong the team's opponent was (the sample of seat-opponents.py names it).
    python seat-by-opponent.py SAMPLE.json SEAT-DETAIL.json ACTIVE.json
"""
import json, sys
from pathlib import Path
VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
sample = json.loads(Path(sys.argv[1]).read_text())
rows = json.loads(Path(sys.argv[2]).read_text())["rows"]
rating = {k: v[1] for k, v in json.loads(Path(sys.argv[3]).read_text()).items()}
at = 0
groups = {"opponent 1900+": [], "opponent 1700-1899": [], "opponent below 1700": []}
for entry in sample:
    moves, white, team, opponent = entry[0], entry[1], entry[2], entry[3] if len(entry) > 3 else None
    count = (len(moves) + 1) // 2 if white else len(moves) // 2
    mine = rows[at:at + count]
    at += count
    assert all(r["team"] == team for r in mine), (team, mine[:1])
    r = rating.get(opponent, 1500.0)
    groups["opponent 1900+" if r >= 1900 else "opponent 1700-1899" if r >= 1700 else "opponent below 1700"].extend(mine)
assert at == len(rows), (at, len(rows))
lose = lambda pair, best: (not pair[0]) and pair[1] <= -300 and best >= -100
for label, pick in groups.items():
    level = [r for r in pick if -1 <= sum(VALUE[c.lower()] * (1 if c.isupper() == (r["fen"].split()[1] == "w") else -1) for c in r["fen"].split()[0] if c.isalpha()) <= 1]
    n = max(1, len(level))
    print(f"{label:20s} {len(level):5d} level moves | lose a piece avoidably: team {1000 * sum(lose(r['theirs2'], r['best2']) for r in level) / n:5.1f}, ours {1000 * sum(lose(r['ours2'], r['best2']) for r in level) / n:5.1f}"
          f" | win a piece: team {1000 * sum(not r['theirs2'][0] and r['theirs2'][1] >= 300 for r in level) / n:5.1f}, ours {1000 * sum(not r['ours2'][0] and r['ours2'][1] >= 300 for r in level) / n:5.1f}"
          f" | a piece could be won: {1000 * sum(r['best2'] >= 300 for r in level) / n:5.1f} | nothing saves everything: {1000 * sum(r['best2'] <= -300 for r in level) / n:5.1f}")
