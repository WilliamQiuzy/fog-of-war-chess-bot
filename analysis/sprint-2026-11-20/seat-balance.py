"""seat-detail's positions by the material balance of the side to move: how often a piece is lost avoidably, ours and the teams'."""
import json, sys
from collections import defaultdict
from pathlib import Path
VALUE = {"p": 1, "n": 3, "b": 3, "r": 5, "q": 9, "k": 0}
data = json.loads(Path(sys.argv[1]).read_text())
lose = lambda pair, best: (not pair[0]) and pair[1] <= -300 and best >= -100
acc = defaultdict(lambda: defaultdict(float))
for r in data["rows"]:
    board, turn = r["fen"].split()[0], r["fen"].split()[1]
    white = turn == "w"
    bal = sum(VALUE[c.lower()] * (1 if c.isupper() == white else -1) for c in board if c.isalpha())
    bucket = "behind 5+" if bal <= -5 else "behind 2-4" if bal <= -2 else "level" if bal <= 1 else "ahead 2-4" if bal <= 4 else "ahead 5+"
    for key in (bucket, "all"):
        a = acc[key]
        a["n"] += 1
        a["team"] += lose(r["theirs"], r["best"]); a["ours"] += lose(r["ours"], r["best"])
        a["teamking"] += r["theirs"][0]; a["ourking"] += r["ours"][0]
        a["teamnet"] += max(r["theirs"][1], -1000); a["ournet"] += max(r["ours"][1], -1000)
        a["same"] += r["move"] == r["played"]
sound = "ours2" in data["rows"][0]
if sound:   # the stricter judge: captures that lose the capturer's king are no captures, promotions count
    level = [r for r in data["rows"] if -1 <= sum(VALUE[c.lower()] * (1 if c.isupper() == (r["fen"].split()[1] == "w") else -1) for c in r["fen"].split()[0] if c.isalpha()) <= 1]
    for label, rows in (("level", level), ("all", data["rows"])):
        m = len(rows)
        print(f"sound judge, {label:5s} {m:6d} moves | avoidable piece loss / 1000: team {1000 * sum(lose(r['theirs2'], r['best2']) for r in rows) / m:5.1f}, ours {1000 * sum(lose(r['ours2'], r['best2']) for r in rows) / m:5.1f}"
              f" | king lost: team {1000 * sum(r['theirs2'][0] for r in rows) / m:5.1f}, ours {1000 * sum(r['ours2'][0] for r in rows) / m:5.1f} | mean net cp: team {sum(max(r['theirs2'][1], -1000) for r in rows) / m:+6.1f}, ours {sum(max(r['ours2'][1], -1000) for r in rows) / m:+6.1f}")
for key in ("behind 5+", "behind 2-4", "level", "ahead 2-4", "ahead 5+", "all"):
    a = acc[key]; n = a["n"]
    print(f"{key:11s} {int(n):6d} moves ({n / acc['all']['n']:4.0%}) | avoidable piece loss / 1000: team {1000 * a['team'] / n:5.1f}, ours {1000 * a['ours'] / n:5.1f} | king lost: team {1000 * a['teamking'] / n:5.1f}, ours {1000 * a['ourking'] / n:5.1f} | mean net cp: team {a['teamnet'] / n:+6.1f}, ours {a['ournet'] / n:+6.1f} | same move {a['same'] / n:.0%}")
