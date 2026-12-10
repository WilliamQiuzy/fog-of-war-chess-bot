"""Our own ladder games (listings given): pairs against the same team with the same colour that share a long
opening, with their results.  Which opponents replay a game against us?  Scratch (2026-12-08).

    PYTHONPATH=~/fow-sprint/repo python repeats.py REPLAYS MIN_SHARED LISTING...
"""
import collections
import json
import sys
from pathlib import Path

from sprint.data.replay_store import _shard_paths, iter_shard_records

US = "<team-player-id>"
replays, shared_min, listings = Path(sys.argv[1]).expanduser(), int(sys.argv[2]), sys.argv[3:]
listed = {}
for name in listings:
    for game in json.loads(Path(name).expanduser().read_text()):
        listed[game["id"]] = game
moves = {}
for shard in _shard_paths(replays, "compact"):
    for record in iter_shard_records(shard):
        if record.get("id") in listed:
            moves[record["id"]] = record["moves"]
groups = collections.defaultdict(list)
for key, game in listed.items():
    if key not in moves:
        continue
    white = game["whitePlayerId"] == US
    points = 0.5 if game["result"] == "1/2-1/2" else float((game["result"] == "1-0") == white)
    other = game["black"] if white else game["white"]
    other_version = game["blackVersion"] if white else game["whiteVersion"]
    groups[(other, "W" if white else "B")].append((game["createdAt"][:16], points, other_version, moves[key], key,
                                                   game["whiteVersion"] if white else game["blackVersion"]))
rows = []
for (other, colour), games in groups.items():
    games.sort()
    best = collections.defaultdict(int)
    for i, a in enumerate(games):
        for b in games[i + 1:]:
            same = next((k for k, (x, y) in enumerate(zip(a[3], b[3])) if x != y), min(len(a[3]), len(b[3])))
            if same >= shared_min:
                rows.append((other, colour, same, a[1], b[1], len(a[3]), len(b[3]), a[0][5:], b[0][5:], a[2], b[2], a[5], b[5], a[4], b[4]))
for row in sorted(rows, key=lambda row: (row[0], row[1], -row[2])):
    print(*row)
teams = collections.Counter((row[0], row[1]) for row in rows)
print(len(rows), "pairs sharing", shared_min, "plies or more; by team and our colour:", dict(teams))
