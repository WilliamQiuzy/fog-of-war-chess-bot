"""Pull one team's games out of the compact replay archive into one JSON-lines file (moves, clocks, sides).
    python extract.py TEAM MIN_VERSION OUT.jsonl
One-off analysis script, not repository code.
"""
import glob, gzip, json, sys
from pathlib import Path

team, least, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
root = Path.home() / "fow-sprint/data/replays"
kept = 0
with out.open("w") as sink:
    for path in sorted(glob.glob(str(root / "compact-*.jsonl.gz"))):
        with gzip.open(path, "rt") as source:
            for line in source:
                if team not in line:
                    continue
                d = json.loads(line)
                for side in ("white", "black"):
                    if d[side] == team and d[side + "Version"] >= least:
                        d["side"] = side
                        sink.write(json.dumps(d) + "\n")
                        kept += 1
                        break
print(kept, "games ->", out)
