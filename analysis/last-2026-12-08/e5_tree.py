"""Knight Vision v37 as White after 1.d4 e5 2.dxe5 d6 3.Nf3 Nc6 4.exd6 Bxd6 5.e4: the games, by Black's team, and the tree."""
import json, gzip, collections, sys
from pathlib import Path
LINE = "d2d4 e7e5 d4e5 d7d6 g1f3 b8c6 e5d6 f8d6 e2e4".split()
rows = {}
for shard in sorted((Path.home() / "fow-sprint/data/replays").glob("compact-*.jsonl.gz")):
    try:
        with gzip.open(shard, "rt") as f:
            for line in f:
                r = json.loads(line)
                if r.get("whitePlayerId") == "knight-vision" and r.get("whiteVersion") == 37 and r.get("moves", [])[:len(LINE)] == LINE:
                    rows[r["id"]] = r
    except (EOFError, OSError, ValueError):
        continue
for x in json.load(open("kv-white-new.json")):
    if x["moves"][:len(LINE)] == LINE:
        rows.setdefault(x["id"], x)
rows = sorted(rows.values(), key=lambda r: r["createdAt"])
pts = lambda r: {"0-1": 1.0, "1/2-1/2": 0.5}.get(r["result"], 0.0)
for r in rows:
    print(r["id"], r["createdAt"][5:16], str(r.get("black"))[:14].ljust(14), "v", r.get("blackVersion"), r["result"], len(r["moves"]), " ".join(r["moves"][9:17]))
def tree(games, depth, maxd):
    nxt = collections.defaultdict(list)
    for r in games:
        if len(r["moves"]) > depth:
            nxt[r["moves"][depth]].append(r)
    for k, v in sorted(nxt.items(), key=lambda kv: -len(kv[1])):
        if len(v) >= 2:
            who = "B" if depth % 2 else "W"
            print(" " * (depth - 9) + f"{depth+1}{who} {k} n={len(v)} black={sum(map(pts, v))}")
            if depth + 1 < maxd:
                tree(v, depth + 1, maxd)
tree(rows, 9, int(sys.argv[1]) if len(sys.argv) > 1 else 30)
