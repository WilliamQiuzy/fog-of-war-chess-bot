"""Do the strong teams answer the same moves the same way?  If a team's bot is deterministic, a game it lost
can be played against it again.

For every team rated MIN or more, in its newest archived version: how often it repeats its reply when the game
so far is the same (by ply), how many of its games are exact copies of another, and for its lost games the
chance that playing the winner's moves again meets the same replies to the end.
    python repeat-lines.py [MIN_RATING] [OUT.json]
"""
import gzip, glob, json, sys
from collections import Counter, defaultdict
from pathlib import Path

HOME = Path.home()
floor = float(sys.argv[1]) if len(sys.argv) > 1 else 1850.0
out = Path(sys.argv[2]) if len(sys.argv) > 2 else None
board = json.loads(sorted((HOME / "fow/data").glob("leaderboard-*.json"))[-1].read_text())
rating = {p["name"]: float(p["rating"]) for p in board["players"] if p.get("rating") is not None}
strong = {name for name, value in rating.items() if value >= floor}

games, seen = [], set()
for path in sorted(glob.glob(str(HOME / "fow/data/replays/compact-*.jsonl.gz"))):
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if not line.endswith("\n"):
                break
            r = json.loads(line)
            if r["id"] in seen or not r.get("moves") or r.get("result") not in ("1-0", "0-1", "1/2-1/2"):
                continue
            seen.add(r["id"])
            if r["white"] in strong or r["black"] in strong:
                games.append((r["white"], r["black"], r.get("whiteVersion"), r.get("blackVersion"), tuple(r["moves"]), r["result"], r["createdAt"][:16], r["id"]))
print(f"{len(games)} games with a team rated {floor:.0f}+ ({len(strong)} teams)", flush=True)

newest = defaultdict(int)
for white, black, wv, bv, *_ in games:
    newest[white] = max(newest[white], wv or 0)
    newest[black] = max(newest[black], bv or 0)

report = {}
for team in sorted(strong, key=lambda name: -rating[name]):
    line = [f"{team} ({rating[team]:.0f}, v{newest[team]})"]
    report[team] = {}
    for colour in (0, 1):
        mine = [g for g in games if g[colour] == team and g[2 + colour] == newest[team]]
        if len(mine) < 20:
            line.append(f"{'white' if colour == 0 else 'black'}: {len(mine)} games")
            continue
        replies = defaultdict(Counter)   # the game so far -> what the team played
        for g in mine:
            key = colour
            for ply, move in enumerate(g[4]):
                if ply % 2 == colour:
                    replies[key][move] += 1
                key = hash((key, move))
        # how often the team repeats its usual reply where the same game was reached again, by ply
        again = defaultdict(lambda: [0, 0])
        for g in mine:
            key = colour
            for ply, move in enumerate(g[4]):
                if ply % 2 == colour and sum(replies[key].values()) >= 2:
                    bucket = min(ply // 10, 4)
                    again[bucket][0] += replies[key][move] - 1   # others that did the same, of the others there
                    again[bucket][1] += sum(replies[key].values()) - 1
                key = hash((key, move))
        copies = Counter(g[4] for g in mine)
        doubled = sum(count for count in copies.values() if count > 1)
        lost = [g for g in mine if g[5] == ("0-1" if colour == 0 else "1-0")]
        # a lost game played again: the chance of the same replies all the way, and how far the archive vouches for it
        best = []
        for g in lost:
            key, chance, vouched = colour, 1.0, 0
            for ply, move in enumerate(g[4]):
                if ply % 2 == colour:
                    total = sum(replies[key].values())
                    if total >= 3:
                        chance *= replies[key][move] / total
                        vouched = ply
                key = hash((key, move))
            best.append((copies[g[4]], vouched, chance, len(g[4]), g[1 - colour], g[7]))
        best.sort(reverse=True)
        same = " ".join(f"{10 * b}+:{again[b][0] / max(1, again[b][1]):.0%}({again[b][1]})" for b in sorted(again))
        top = "; ".join(f"x{c} vouched to ply {v}/{n} chance {p:.2f} by {who} [{gid}]" for c, v, p, n, who, gid in best[:3])
        line.append(f"{'white' if colour == 0 else 'black'}: {len(mine)} games, {len(lost)} lost, exact copies {doubled / len(mine):.0%} | same reply when the game so far is the same, by ply {same} | lost lines: {top}")
        report[team]["white" if colour == 0 else "black"] = {"games": len(mine), "lost": len(lost), "copies": doubled / len(mine),
            "again": {str(10 * b): [again[b][0], again[b][1]] for b in again}, "lines": best[:20]}
    print("\n   ".join(line), flush=True)
if out:
    out.write_text(json.dumps(report))
