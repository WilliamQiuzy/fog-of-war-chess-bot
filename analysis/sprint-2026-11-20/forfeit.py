"""Who lost on time in a match, and with what clocks."""
import json, sys
from pathlib import Path
for name in sys.argv[1:]:
    folder = Path.home() / "fow/runs/arena" / name
    rows = []
    games = 0
    for path in sorted(folder.glob("pair*.json")):
        game = json.loads(path.read_text())
        games += 1
        reason = game.get("reason") or game.get("termination") or ""
        if "forfeit" not in str(reason).lower() and "time" not in str(reason).lower():
            continue
        clocks = game["frames"][-1].get("clocks")
        rows.append((path.name, game.get("white"), game.get("winner"), game.get("result"), reason, clocks, len(game["frames"])))
    print(name, games, "games,", len(rows), "on time")
    for row in rows:
        print("  ", row)
