"""Belief update time by belief size, for our side (A) in a match, and the search time and depth at the cap."""
import json, sys
from pathlib import Path
q = lambda xs, f: sorted(xs)[int(f * (len(xs) - 1))] if xs else float("nan")
for name in sys.argv[1:]:
    rows = []
    for path in sorted((Path.home() / "fow/runs/arena" / name).glob("pair*-a?.json")):
        g = json.loads(path.read_text())
        side = "white" if g["white"] == "A" else "black"
        rows += [json.loads(l) for l in g["privateDiagnostics"][side].splitlines() if l.startswith("{")]
    print(name, len(rows), "moves")
    for low, high in ((0, 2000), (2000, 10000), (10000, 39999), (39999, 10 ** 9)):
        g = [r for r in rows if low <= r.get("particles", 0) < high]
        if g:
            b = [r.get("belief_ms", 0) for r in g]; m = [r.get("ms", 0) for r in g]; d = [r.get("depth", 0) for r in g]
            print(f"  belief {low:6d}-{min(high, 99999):6d}: {len(g):6d} moves ({len(g) / len(rows):4.0%}) | belief update ms median {q(b, .5):6.0f}, 90% {q(b, .9):6.0f}, max {max(b):6.0f} | search ms median {q(m, .5):5.0f} | depth median {q(d, .5)} | budget median {q([r.get('budget', 0) for r in g], .5):.1f}s")
