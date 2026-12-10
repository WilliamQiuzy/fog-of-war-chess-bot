"""Clock left at the end and depth by number of particles, for our side (A) in saved games of a match."""
import json, sys
from collections import Counter, defaultdict
from pathlib import Path
q = lambda xs, f: sorted(xs)[int(f * (len(xs) - 1))] if xs else float("nan")
for name in sys.argv[1:]:
    folder = Path.home() / "fow/runs/arena" / name
    left = []; lost_left = []; by = defaultdict(list); spare = []; early = defaultdict(list)
    for path in sorted(folder.glob("pair*-a?.json")):
        game = json.loads(path.read_text())
        white = game["white"] == "A"
        side = "white" if white else "black"
        clocks = game["frames"][-1].get("clocks")
        if clocks:
            left.append(clocks[0 if white else 1])
        rows = [json.loads(line) for line in game["privateDiagnostics"][side].splitlines() if line.startswith("{")]
        for row in rows:
            n = row.get("particles", 0)
            if n <= 1:
                continue
            bucket = "1-20" if n <= 20 else "21-200" if n <= 200 else "201-1000" if n <= 1000 else "1001+"
            by[bucket].append((row["depth"], row["ms"], row.get("budget", 0) * 1000))
            early[min(row.get("n", 0) // 10, 6)].append((row["depth"], row["ms"], n))
    print(f"{name}: clock left at the end: median {q(left, .5):.0f}s, 10% {q(left, .1):.0f}s, min {min(left):.0f}s")
    for bucket in ("1-20", "21-200", "201-1000", "1001+"):
        rows = by[bucket]
        if not rows:
            continue
        depths = Counter(d for d, _, _ in rows)
        share = {d: round(c / len(rows), 2) for d, c in sorted(depths.items()) if c / len(rows) >= 0.03}
        print(f"  particles {bucket:9s} {len(rows):6d} moves | depth {share} | ms median {q([m for _, m, _ in rows], .5):.0f} | budget median {q([b for _, _, b in rows], .5):.0f}")
    for stage in sorted(early):
        rows = early[stage]
        print(f"  own move {stage * 10:2d}+: {len(rows):5d} | depth median {q([d for d, _, _ in rows], .5)} | ms median {q([m for _, m, _ in rows], .5):.0f} | particles median {q([n for _, _, n in rows], .5)}")
