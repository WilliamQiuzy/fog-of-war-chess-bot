"""How many different games a match really holds, and its score with every distinct game counted once."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
for name in sys.argv[1:]:
    folder = Path.home() / "fow/runs/arena" / name
    games = defaultdict(list)
    prefix = Counter()
    for path in sorted(folder.glob("pair*-a?.json")):
        g = json.loads(path.read_text())
        moves = tuple(f["move"] for f in g["frames"][1:])
        white = g["white"] == "A"
        points = 0.5 if g["result"] == "1/2-1/2" else float((g["result"] == "1-0") == white)
        games[(white, moves)].append(points)
        prefix[(white, moves[:12])] += 1
    n = sum(len(v) for v in games.values())
    if not n:
        continue
    raw = sum(sum(v) for v in games.values()) / n
    once = sum(v[0] for v in games.values()) / len(games)
    top = sorted((len(v) for v in games.values()), reverse=True)[:4]
    print(f"{name:28s} games {n:4d} | distinct {len(games):4d} ({len(games) / n:4.0%}) | biggest repeats {top} | distinct 12-ply openings {len(prefix):4d} | A raw {raw:.1%} | A over distinct games {once:.1%}")
