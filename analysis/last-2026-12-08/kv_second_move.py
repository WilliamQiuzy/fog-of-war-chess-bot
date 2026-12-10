"""Knight Vision as White after 1.d4 c6 in the archive: its second moves, and how far games share the lost game's line."""
import collections, gzip, json, sys
from pathlib import Path
US = "<team-player-id>"
game = [f["move"] for f in json.load(open(sys.argv[1]))["frames"] if f.get("move")]
rows = []
for shard in sorted((Path.home() / "fow-sprint/data/replays").glob("compact-*.jsonl.gz")):
    try:
        with gzip.open(shard, "rt") as lines:
            for line in lines:
                r = json.loads(line)
                if r.get("whitePlayerId") == "knight-vision" and r.get("whiteVersion") == 37 and r.get("moves", [])[:2] == ["d2d4", "c7c6"]:
                    rows.append(r)
    except (EOFError, OSError, ValueError):
        continue
seen = {}
for r in rows:
    seen[r["id"]] = r
rows = list(seen.values())
print(len(rows), "games of Knight Vision v37 as White after 1.d4 c6;", sum(r["blackPlayerId"] == US for r in rows), "against us")
print("its 2nd move, all:", collections.Counter(r["moves"][2] for r in rows).most_common())
print("its 2nd move, vs us:", collections.Counter(r["moves"][2] for r in rows if r["blackPlayerId"] == US).most_common())
def shared(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n
def pts(r):
    return {"0-1": 1.0, "1/2-1/2": 0.5}.get(r["result"], 0.0)
bf4 = sorted((r for r in rows if r["moves"][2] == "c1f4"), key=lambda r: -shared(r["moves"], game))
print(len(bf4), "with 2.Bf4; Black's points", sum(map(pts, bf4)))
for r in bf4[:25]:
    print(r["id"], r.get("createdAt", "")[:16], "us" if r["blackPlayerId"] == US else r["blackPlayerId"][:10], "v", r.get("blackVersion"), "shared plies", shared(r["moves"], game), "plies", len(r["moves"]), r["result"])
