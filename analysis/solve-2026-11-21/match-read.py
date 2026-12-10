"""Where a running (or finished) local match stands: bot A's score over the games written so far.
    python match-read.py MATCH_DIR [...]
One-off analysis script, not repository code.
"""
import glob, hashlib, json, math, sys
from pathlib import Path

for folder in sys.argv[1:]:
    games, seen = [], set()
    for path in sorted(glob.glob(str(Path(folder) / "pair*.json"))):
        try:
            d = json.loads(Path(path).read_text())
        except json.JSONDecodeError:
            continue  # being written
        a_white = path.endswith("-aw.json")
        points = 0.5 if d["result"] == "1/2-1/2" else float((d["result"] == "1-0") == a_white)
        digest = hashlib.sha256(" ".join(f["move"] for f in d["frames"][1:]).encode()).hexdigest()
        failed = d.get("failedSide")
        games.append((points, a_white, (a_white, digest) in seen, failed, len(d["frames"]) - 1, d["reason"]))
        seen.add((a_white, digest))
    n = len(games)
    if not n:
        print(f"{Path(folder).name}: nothing yet")
        continue
    score = sum(g[0] for g in games) / n
    wins, draws = sum(g[0] == 1 for g in games), sum(g[0] == 0.5 for g in games)
    error = math.sqrt(sum((g[0] - score) ** 2 for g in games) / n / n)
    white = [g[0] for g in games if g[1]]
    black = [g[0] for g in games if not g[1]]
    a_failed = sum(g[3] is not None and (g[3] == "white") == g[1] for g in games)
    b_failed = sum(g[3] is not None and (g[3] == "white") != g[1] for g in games)
    print(f"{Path(folder).name}: A scores {score:.1%} +- {error:.1%} of {n} (+{wins} ={draws} -{n - wins - draws}), "
          f"as White {sum(white) / max(1, len(white)):.0%} of {len(white)}, as Black {sum(black) / max(1, len(black)):.0%} of {len(black)}; "
          f"repeated games {sum(g[2] for g in games)}; failures A {a_failed} B {b_failed}; mean plies {sum(g[4] for g in games) / n:.0f}")
