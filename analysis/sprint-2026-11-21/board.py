"""Leaderboard top places, our place, and v9's performance rating from our ladder games."""
import json, math, os, sys, urllib.request
d = json.load(urllib.request.urlopen("https://6s890.lids.mit.edu/api/leaderboard", timeout=30))
print({k: v for k, v in d.items() if not isinstance(v, (list, dict))})
key = [k for k, v in d.items() if isinstance(v, list)][0]
rows = [r for r in d[key] if r.get("rating") is not None]
print("fields:", list(rows[0].keys()))
rows.sort(key=lambda r: -r["rating"])
for i, r in enumerate(rows, 1):
    name = r.get("name") or r.get("teamName") or r.get("team")
    if i <= 16 or name == "Preface":
        print("%3d %7.1f games %5s v%s %s %s" % (i, r["rating"], r.get("games"), r.get("activeVersion"), name,
              " ".join(k for k in ("staff", "external", "isStaff", "isExternal", "provisional") if r.get(k))))
s = json.load(open(os.path.expanduser("~/fow-sprint/data/ladder/summary.json")))
for version in (7, 9):
    games = [g for g in s["games"] if g.get("version") == version]
    points = sum(g["points"] for g in games)
    lo, hi = 1000.0, 2600.0
    for _ in range(60):
        mid = (lo + hi) / 2
        expect = sum(1 / (1 + 10 ** ((g["opponent_rating"] - mid) / 400)) for g in games)
        lo, hi = (mid, hi) if expect < points else (lo, mid)
    info = sum((lambda e: e * (1 - e))(1 / (1 + 10 ** ((g["opponent_rating"] - lo) / 400))) for g in games)
    se = 400 / math.log(10) / math.sqrt(info)
    print("v%d: %d games, %.1f points, performance %.0f +- %.0f (one standard error)" % (version, len(games), points, lo, se))
games = sorted((g for g in s["games"] if g.get("version") == 9), key=lambda g: g["created"])
for label, part in (("first 42", games[:42]), ("games 43-130", games[42:]), ("last 40", games[-40:])):
    points = sum(g["points"] for g in part)
    lo, hi = 1000.0, 2600.0
    for _ in range(60):
        mid = (lo + hi) / 2
        expect = sum(1 / (1 + 10 ** ((g["opponent_rating"] - mid) / 400)) for g in part)
        lo, hi = (mid, hi) if expect < points else (lo, mid)
    print("  %s: %.1f / %d, performance %.0f" % (label, points, len(part), lo))
from collections import Counter
loss = Counter(g["ending"] for g in games if g["points"] == 0)
draw = Counter(g["ending"] for g in games if g["points"] == 0.5)
print("v9 losses:", sum(loss.values()), dict(loss))
print("v9 draws:", sum(draw.values()), dict(draw))
print("v9 wins:", sum(1 for g in games if g["points"] == 1))
strong = [g for g in games if g["opponent_rating"] >= 1900]
print("vs 1900+: wins %d draws %d losses %d" % (sum(g["points"] == 1 for g in strong), sum(g["points"] == 0.5 for g in strong), sum(g["points"] == 0 for g in strong)))
