"""What our bot (A) believed at the move after which its king was taken."""
import json, os, sys
WHO = os.environ.get("WHO", "A")  # the side looked at
from collections import Counter
from pathlib import Path
q = lambda xs, f: sorted(xs)[int(f * (len(xs) - 1))] if xs else float("nan")
for name in sys.argv[1:]:
    folder = Path.home() / "fow/runs/arena" / name
    rows = []
    for path in sorted(folder.glob("pair*-a?.json")):
        game = json.loads(path.read_text())
        white = game["white"] == WHO
        lost = game["result"] == ("0-1" if white else "1-0")
        if not lost or game["reason"] != "King capturable":
            continue
        side = "white" if white else "black"
        lines = [json.loads(l) for l in game["privateDiagnostics"][side].splitlines() if l.startswith("{")]
        if lines:
            rows.append(lines[-1])
    n = len(rows)
    print(f"{name}: {n} games lost by king capture")
    zero = [r for r in rows if r.get("p_loss", 0) <= 0.001]
    low = [r for r in rows if 0.001 < r.get("p_loss", 0) <= 0.2]
    high = [r for r in rows if r.get("p_loss", 0) > 0.2]
    for label, group in (("believed safe (p_loss ~ 0)", zero), ("some risk seen (<= 0.2)", low), ("large risk seen (> 0.2)", high)):
        if not group:
            continue
        sizes = Counter("1-20" if r["particles"] <= 20 else "21-200" if r["particles"] <= 200 else "201-2000" if r["particles"] <= 2000 else "2001-19999" if r["particles"] < 20000 else "20000 (full)" for r in group)
        print(f"  {label:28s} {len(group):3d} ({len(group) / n:.0%}) | belief size {dict(sorted(sizes.items()))} | check mass median {q([r.get('check_mass', 0) for r in group], .5):.3f} | "
              f"degraded {sum(bool(r.get('degraded')) for r in group)} | value median {q([r['value'] for r in group], .5):+.2f} | depth median {q([r['depth'] for r in group], .5)}")
