"""Belief update time per move for both sides of a match, by belief size."""
import json, sys
from collections import defaultdict
from pathlib import Path
q = lambda xs, f: sorted(xs)[int(f * (len(xs) - 1))] if xs else float("nan")
for name in sys.argv[1:]:
    folder = Path.home() / "fow/runs/arena" / name
    data = {"A": defaultdict(list), "B": defaultdict(list)}
    for path in sorted(folder.glob("pair*-a?.json")):
        game = json.loads(path.read_text())
        for side in ("white", "black"):
            who = game[side]
            for line in game["privateDiagnostics"][side].splitlines():
                if not line.startswith("{"):
                    continue
                row = json.loads(line)
                n = row.get("particles", 0)
                bucket = "<2000" if n < 2000 else "2000-19999" if n < 20000 else "20000"
                data[who][bucket].append(row.get("belief_ms", 0.0))
    for who in "AB":
        print(name, who, {b: f"n={len(v)} median {q(v, .5):.0f} ms, 90% {q(v, .9):.0f}, max {max(v):.0f}" for b, v in sorted(data[who].items())})
