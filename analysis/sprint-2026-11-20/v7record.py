"""Our ladder record by version: totals, by opponent rating band, by colour, and the losses."""
import json, os, sys
version = int(sys.argv[1]) if len(sys.argv) > 1 else 7
s = json.load(open(os.path.expanduser("~/fow-sprint/data/ladder/summary.json")))
games = sorted((g for g in s["games"] if g.get("version") == version), key=lambda g: g["created"])
print(f"version {version}: {len(games)} games, {sum(g['points'] for g in games)} points, first {games[0]['created'][:16]}, last {games[-1]['created'][:16]}")
bands = [(1900, 9999, "1900+"), (1700, 1900, "1700-1899"), (0, 1700, "<1700")]
for low, high, label in bands:
    rows = [g for g in games if low <= g["opponent_rating"] < high]
    print(f"  {label:10s} {sum(g['points'] for g in rows):5.1f} / {len(rows)}")
for colour in ("white", "black"):
    rows = [g for g in games if g["colour"] == colour]
    print(f"  as {colour}: {sum(g['points'] for g in rows)} / {len(rows)}")
print("  slowest seconds per move:", max(g["seconds_per_move"] for g in games))
for g in games:
    if g["points"] < 1:
        print(f"   {g['created'][11:16]} {g['id']} {g['colour']:5s} {g['points']} vs {g['opponent']} ({g['opponent_rating']:.0f}) plies {g['plies']} | {g['ending']}")
