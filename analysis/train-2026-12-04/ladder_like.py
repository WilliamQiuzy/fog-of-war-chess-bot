"""v12 at 300 ladder games against v11: performance with resampled intervals, fifths of 60, and like for like
(the same opponent VERSION met by both).  Scratch.

    python3 -I ladder_300.py LEADERBOARD_NOW INDEX_JSONL V12_GAMES_JSON
"""
import collections
import json
import random
import sys

ME = "<team-player-id>"
board, index, listed = sys.argv[1:4]
now = {p["id"]: p for p in json.load(open(board))["players"]}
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
for g in json.load(open(listed)):
    games[g["id"]] = g
rows = []
for g in games.values():
    white = g["whitePlayerId"] == ME
    version = g["whiteVersion"] if white else g["blackVersion"]
    other = g["blackPlayerId"] if white else g["whitePlayerId"]
    if version not in (11, 12) or g["result"] not in ("1-0", "0-1", "1/2-1/2") or other not in now or now[other].get("rating") is None:
        continue
    points = 0.5 if g["result"] == "1/2-1/2" else float((g["result"] == "1-0") == white)
    rows.append(dict(v=version, at=g["createdAt"], points=points, other=other, rating=now[other]["rating"],
                     ov=g["blackVersion"] if white else g["whiteVersion"]))
rows.sort(key=lambda r: r["at"])
v11 = [r for r in rows if r["v"] == 11]
v12 = [r for r in rows if r["v"] == 12]


def perf(rs):
    lo, hi = 800.0, 3000.0
    total = sum(r["points"] for r in rs)
    for _ in range(50):
        mid = (lo + hi) / 2
        expect = sum(1 / (1 + 10 ** ((r["rating"] - mid) / 400)) for r in rs)
        lo, hi = (mid, hi) if expect < total else (lo, mid)
    return (lo + hi) / 2


def spread(rs, rng, draws=1000):
    out = sorted(perf([rs[rng.randrange(len(rs))] for _ in rs]) for _ in range(draws))
    return out[int(0.025 * draws)], out[int(0.975 * draws)]


rng = random.Random(7)
for label, rs in (("v11 all", v11), ("v12 all", v12), ("v12 games 1-180", v12[:180]), ("v12 games 181-300", v12[180:])):
    lo, hi = spread(rs, rng)
    n, p = len(rs), sum(r["points"] for r in rs)
    print(f"  {label:20s} {n:4d} games {p / n:5.1%} | opponents {sum(r['rating'] for r in rs) / n:5.0f} | performance {perf(rs):5.0f} ({lo:.0f}..{hi:.0f})")
diffs = sorted(perf([v12[rng.randrange(len(v12))] for _ in v12]) - perf([v11[rng.randrange(len(v11))] for _ in v11]) for _ in range(1000))
print(f"  v12 - v11 performance {perf(v12) - perf(v11):+.0f} ({diffs[25]:+.0f}..{diffs[975]:+.0f}); share of resamples with v12 under 1820: "
      f"{sum(perf([v12[rng.randrange(len(v12))] for _ in v12]) < 1820 for _ in range(1000)) / 1000:.1%}")
for fifth in range(5):
    rs = v12[fifth * 60:fifth * 60 + 60]
    print(f"  v12 games {fifth * 60 + 1:3d}-{fifth * 60 + 60:3d}: {sum(r['points'] for r in rs) / len(rs):5.1%} | opponents {sum(r['rating'] for r in rs) / len(rs):5.0f}"
          f" | performance {perf(rs):5.0f} | games against 2000+ {sum(r['rating'] >= 2000 for r in rs):2d}, points there {sum(r['points'] for r in rs if r['rating'] >= 2000):.1f}")

print("like for like: the same opponent version met by both of ours")
cells = collections.defaultdict(lambda: [[], []])
for r in v11:
    cells[(r["other"], r["ov"])][0].append(r["points"])
for r in v12:
    cells[(r["other"], r["ov"])][1].append(r["points"])
shared = {k: v for k, v in cells.items() if v[0] and v[1]}
n12 = sum(len(b) for _, b in shared.values())
n11 = sum(len(a) for a, _ in shared.values())


def gap(pick):
    """v12's points over v11's rate on the same cells, a v12 game."""
    return sum(sum(b) - len(b) * sum(a) / len(a) for a, b in pick) / max(1, sum(len(b) for _, b in pick))


for label, low, high in (("all", 0, 9999), ("under 1800", 0, 1800), ("1800-1899", 1800, 1900), ("1900+", 1900, 9999), ("2000+", 2000, 9999)):
    pick = [v for k, v in shared.items() if low <= now[k[0]]["rating"] < high]
    if not pick:
        continue
    draws = []
    for _ in range(2000):
        draws.append(gap([([rng.choice(a) for _ in a], [rng.choice(b) for _ in b]) for a, b in pick]))
    draws.sort()
    a_n, b_n = sum(len(a) for a, _ in pick), sum(len(b) for _, b in pick)
    print(f"  {label:10s} {len(pick):3d} opponent versions | v11 {sum(sum(a) for a, _ in pick) / a_n:5.1%} of {a_n:3d} | v12 {sum(sum(b) for _, b in pick) / b_n:5.1%} of {b_n:3d}"
          f" | v12 over v11's rate on the same cells {gap(pick):+6.1%} a game ({draws[50]:+.1%}..{draws[1950]:+.1%})")
print(f"  ({n12} of {len(v12)} v12 games and {n11} of {len(v11)} v11 games are in shared cells)")
new = collections.defaultdict(list)
for (other, ov), (a, b) in cells.items():
    if b and not a:
        new[other].append((ov, len(b), sum(b)))
print("v12's games against opponent versions v11 never met, strongest first (version: points of games)")
for other in sorted(new, key=lambda o: -now[o]["rating"]):
    total, points = sum(n for _, n, _ in new[other]), sum(p for _, _, p in new[other])
    if total >= 4:
        print(f"  {now[other]['name'][:22]:22s} {now[other]['rating']:5.0f} | {points:4.1f} of {total:2d} | " + ", ".join(f"v{ov}: {p:g} of {n}" for ov, n, p in sorted(new[other])))
fresh = [r for r in v12 if not cells[(r["other"], r["ov"])][0]]
old = [r for r in v12 if cells[(r["other"], r["ov"])][0]]
for label, rs in (("v12 vs versions v11 met", old), ("v12 vs versions new since", fresh)):
    print(f"  {label:26s} {len(rs):3d} games {sum(r['points'] for r in rs) / len(rs):5.1%} | opponents {sum(r['rating'] for r in rs) / len(rs):5.0f} | performance {perf(rs):5.0f}")
