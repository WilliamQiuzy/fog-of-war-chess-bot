"""repeat-lines for the whole field, one line a team: how often a team's reply is the same when the game so far is
the same (plies 10-19, 20-29, 30+), in the version it has active now (ACTIVE.json: name -> version) if archived.
    python repeat-all.py ACTIVE.json [MIN_RATING]
"""
import gzip, glob, json, sys
from collections import Counter, defaultdict
from pathlib import Path

HOME = Path.home()
active = json.loads(Path(sys.argv[1]).read_text())
floor = float(sys.argv[2]) if len(sys.argv) > 2 else 1550.0
games, seen = defaultdict(list), set()
for path in sorted(glob.glob(str(HOME / "fow/data/replays/compact-*.jsonl.gz"))):
    with gzip.open(path, "rt") as handle:
        for line in handle:
            if not line.endswith("\n"):
                break
            r = json.loads(line)
            if r["id"] in seen or not r.get("moves"):
                continue
            seen.add(r["id"])
            for colour, name, version in ((0, r["white"], r.get("whiteVersion")), (1, r["black"], r.get("blackVersion"))):
                if name in active and active[name][1] >= floor:
                    games[name].append((colour, version, r["moves"]))
for name in sorted(games, key=lambda n: -active[n][1]):
    versions = Counter(v for _, v, _ in games[name])
    wanted = active[name][0] if versions.get(active[name][0], 0) >= 40 else max(versions, key=lambda v: (versions[v] >= 40, v or 0))
    mine = [g for g in games[name] if g[1] == wanted][-6000:]
    replies = defaultdict(Counter)
    for colour, _, moves in mine:
        key = colour
        for ply, move in enumerate(moves):
            if ply % 2 == colour:
                replies[key][move] += 1
            key = hash((key, move))
    again = defaultdict(lambda: [0, 0])
    for colour, _, moves in mine:
        key = colour
        for ply, move in enumerate(moves):
            if ply % 2 == colour:
                total = sum(replies[key].values())
                if total >= 2:
                    bucket = min(ply // 10, 3)
                    again[bucket][0] += replies[key][move] - 1
                    again[bucket][1] += total - 1
            key = hash((key, move))
    text = " ".join(f"{10 * b}+:{again[b][0] / max(1, again[b][1]):4.0%}({again[b][1]})" for b in range(4))
    print(f"{name[:24]:24s} {active[name][1]:5.0f} active v{active[name][0]} measured v{wanted} {len(mine):5d} games | {text}", flush=True)
