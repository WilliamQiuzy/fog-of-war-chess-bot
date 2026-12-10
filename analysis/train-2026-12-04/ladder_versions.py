"""v12 on the ladder against v11: by opponent band, by the opponent, by halves, performance rating.  Scratch.

    python3 -I ladder_v12.py LEADERBOARD_THEN LEADERBOARD_NOW INDEX_JSONL V12_GAMES_JSON
"""
import collections
import json
import math
import sys

ME = "<team-player-id>"
old, new, index, v12 = sys.argv[1:5]


def ratings(path):
    return {p["id"]: p for p in json.load(open(path))["players"]}


then, now = ratings(old), ratings(new)
games = {}
for text in open(index):
    if not text.endswith("\n"):
        continue
    try:
        g = json.loads(text)
    except ValueError:
        continue
    if ME in (g.get("whitePlayerId"), g.get("blackPlayerId")):
        games[g["id"]] = g
for g in json.load(open(v12)):
    games[g["id"]] = g
rows = []
for g in games.values():
    white = g["whitePlayerId"] == ME
    version = g["whiteVersion"] if white else g["blackVersion"]
    if version not in (11, 12) or g["result"] not in ("1-0", "0-1", "1/2-1/2"):
        continue
    points = 0.5 if g["result"] == "1/2-1/2" else float((g["result"] == "1-0") == white)
    rows.append(dict(v=version, at=g["createdAt"], white=white, points=points, other=g["blackPlayerId"] if white else g["whitePlayerId"],
                     ov=g["blackVersion"] if white else g["whiteVersion"], plies=g.get("plies")))
rows.sort(key=lambda r: r["at"])


def perf(rs, table):
    rs = [r for r in rs if r["other"] in table and table[r["other"]].get("rating") is not None]
    if not rs:
        return float("nan")
    lo, hi = 800.0, 3000.0
    total = sum(r["points"] for r in rs)
    for _ in range(60):
        mid = (lo + hi) / 2
        expect = sum(1 / (1 + 10 ** ((table[r["other"]]["rating"] - mid) / 400)) for r in rs)
        lo, hi = (mid, hi) if expect < total else (lo, mid)
    return (lo + hi) / 2


def band(x):
    return "2000+" if x >= 2000 else "1900s" if x >= 1900 else "1800s" if x >= 1800 else "1700s" if x >= 1700 else "<1700"


def line(label, rs):
    if not rs:
        return
    n, p = len(rs), sum(r["points"] for r in rs)
    known = [now[r["other"]]["rating"] for r in rs if r["other"] in now]
    se = math.sqrt(max(p / n * (1 - p / n), 1e-9) / n)
    print(f"  {label:26s} {n:4d} games {p:6.1f} = {p / n:5.1%} +-{se:4.1%} | opponents now {sum(known) / max(1, len(known)):6.0f}"
          f" | performance (ratings now) {perf(rs, now):6.0f}, (ratings 01:00) {perf(rs, then):6.0f}")


v11 = [r for r in rows if r["v"] == 11]
v12r = [r for r in rows if r["v"] == 12]
print("v11", v11[0]["at"][:16], "..", v11[-1]["at"][:16], "| v12", v12r[0]["at"][:16], "..", v12r[-1]["at"][:16])
line("v11 all", v11)
line("v11 from 12-02", [r for r in v11 if r["at"] >= "2026-12-02"])
line("v12 all", v12r)
line("v12 first 114", v12r[:114])
line("v12 last 66", v12r[114:])
for third in range(3):
    line(f"v12 games {third * 60 + 1}-{third * 60 + 60}", v12r[third * 60:third * 60 + 60])
for colour in (True, False):
    name = "White" if colour else "Black"
    line(f"v11 {name}", [r for r in v11 if r["white"] == colour])
    line(f"v12 {name}", [r for r in v12r if r["white"] == colour])
print("by the opponent's rating now")
for b in ("<1700", "1700s", "1800s", "1900s", "2000+"):
    for label, rs in (("v11", v11), ("v12", v12r), ("v12 first 114", v12r[:114]), ("v12 last 66", v12r[114:])):
        line(f"{b} {label}", [r for r in rs if r["other"] in now and band(now[r["other"]]["rating"]) == b])
print("by opponent (3+ games against v12), strongest first")
by = collections.defaultdict(lambda: [[], []])
for r in v11:
    by[r["other"]][0].append(r)
for r in v12r:
    by[r["other"]][1].append(r)
out = []
for other, (a, b) in by.items():
    if len(b) < 3 or other not in now:
        continue
    sa = sum(r["points"] for r in a) / len(a) if a else float("nan")
    sb = sum(r["points"] for r in b) / len(b)
    met11 = dict(sorted(collections.Counter(r["ov"] for r in a).items()))
    met12 = dict(sorted(collections.Counter(r["ov"] for r in b).items()))
    was = then.get(other, {}).get("rating") or float("nan")
    out.append((now[other]["rating"], f"  {now[other]['name'][:22]:22s} {was:6.0f} -> {now[other]['rating']:6.0f} | v11 {sa:5.0%} of {len(a):3d} | v12 {sb:5.0%} of {len(b):3d}"
                f" | points against v11's rate {(sb - sa) * len(b) if a else float('nan'):+5.1f} | versions met by v11 {met11}, by v12 {met12} | active {now[other].get('activeVersion')}"))
for _, text in sorted(out, reverse=True):
    print(text)
order = sorted(now.values(), key=lambda p: -(p["rating"] or 0))
print(f"Preface: {then[ME]['rating']:.1f} at 01:00 -> {now[ME]['rating']:.1f} now, place {1 + [p['id'] for p in order].index(ME)} of {len(order)}; active record {now[ME]['activeRecord']}")
print("top:", ", ".join(f"{p['name']} {p['rating']:.0f}" for p in order[:16]))
