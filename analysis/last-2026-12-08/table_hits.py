"""Which of our archived ladder games reach an entry of the prepared table, and against whom?  (The v15 review's
check: an entry reached against a team other than Knight Vision would set a belief that team never earned.)

    PYTHONPATH=DIR python table_hits.py REPLAYS TABLE.json LISTING...      (DIR: the unpacked v15 package)
"""
import collections
import json
import sys
from pathlib import Path

from prepare_kv import US, records, turns

replays, table = Path(sys.argv[1]).expanduser(), json.loads(Path(sys.argv[2]).read_text())
listed = {}
for name in sys.argv[3:]:
    for game in json.loads(Path(name).expanduser().read_text()):
        listed[game["id"]] = game
hits = collections.defaultdict(list)
games = 0
for record in records(replays):
    game = listed.get(record.get("id"))
    if game is None:
        continue
    games += 1
    white = game["whitePlayerId"] == US
    other = game["black"] if white else game["white"]
    for number, key, board, uci in turns(record):
        entry = table.get(key)
        if entry is not None:
            kind = ("move" if "move" in entry else "") + ("+known" if "fens" in entry else "")
            truth = board.fen() in entry.get("fens", [board.fen()])
            follows = entry.get("move") in (None, uci)
            hits[(other, "W" if white else "B")].append((game["id"], number, kind, "truth ok" if truth else "TRUTH WRONG", "" if follows else f"played {uci}"))
print(games, "games read of", len(listed), "listed")
for (other, colour), rows in sorted(hits.items()):
    ids = sorted({row[0] for row in rows})
    wrong = [row for row in rows if row[3] != "truth ok"]
    print(f"{other} as {'Black' if colour == 'W' else 'White'}: {len(ids)} games reach {len(rows)} entries; wrong positions {len(wrong)} {wrong[:3]}")
    numbers = collections.Counter((row[1], row[2], row[4]) for row in rows)
    print("   ", sorted(numbers.items())[:14])
