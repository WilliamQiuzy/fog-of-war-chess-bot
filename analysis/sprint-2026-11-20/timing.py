"""How our side spent its clock and how deep it got, over the saved games of a match."""
import json, sys
from collections import Counter
from pathlib import Path
for name in sys.argv[1:]:
    folder = Path.home() / "fow/runs/arena" / name
    depth = Counter(); ms = []; used = []; left = []; nps = []; particles = []
    games = 0
    for path in sorted(folder.glob("pair*-a?.json")):
        game = json.loads(path.read_text())
        side = "white" if game["white"] == "A" else "black"
        rows = [json.loads(line) for line in game["privateDiagnostics"][side].splitlines() if line.startswith("{")]
        rows = [row for row in rows if row.get("particles", 0) > 1]
        if not rows:
            continue
        games += 1
        for row in rows:
            depth[row["depth"]] += 1
            ms.append(row["ms"]); used.append(row["used"]); particles.append(row["particles"])
            if row["ms"] > 0:
                nps.append(row["nodes"] / row["ms"] * 1000)
        clocks = game["frames"][-1].get("clocks") or {}
        if side in clocks:
            left.append(clocks[side])
    total = sum(depth.values())
    ms.sort(); nps.sort(); left.sort(); used.sort()
    q = lambda xs, f: xs[int(f * (len(xs) - 1))] if xs else float("nan")
    print(f"{name}: {games} games, {total} searched moves")
    print("  depth share:", {d: round(c / total, 3) for d, c in sorted(depth.items())})
    print(f"  ms per move: median {q(ms, .5):.0f}, 90% {q(ms, .9):.0f}, max {ms[-1]:.0f} | particles used median {q(used, .5)}, 10% {q(used, .1)}")
    print(f"  nodes/s: median {q(nps, .5) / 1e6:.2f}M, 10% {q(nps, .1) / 1e6:.2f}M")
    print(f"  clock left at the end: median {q(left, .5)}, 10% {q(left, .1)}, min {left[0] if left else None}")
