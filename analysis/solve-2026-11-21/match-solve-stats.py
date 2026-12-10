"""How often the solve ran in a local match, from the tail of bot A's log the referee keeps in each replay
(the last few dozen moves of a game): share of logged moves with a solve, its size and time, the search's time.
    python match-solve-stats.py MATCH_DIR
One-off analysis script, not repository code.
"""
import glob, json, sys
from pathlib import Path

rows, games = [], 0
for path in sorted(glob.glob(str(Path(sys.argv[1]) / "pair*.json"))):
    d = json.loads(Path(path).read_text())
    text = d.get("privateDiagnostics", {}).get("white" if path.endswith("-aw.json") else "black", "")
    lines = []
    for line in text.splitlines():
        if line.startswith("{") and line.endswith("}"):
            try:
                lines.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    if not any("solve" in line for line in lines):
        continue  # a game from before the bot logged it
    games += 1
    rows += lines
mean = lambda values: sum(values) / max(1, len(values))
solved = [r for r in rows if "solve" in r]
searched = [r for r in rows if (r.get("particles") or 0) > 0 and (r.get("nodes") or 0) > 0]
print(f"{games} games with solve lines, {len(rows)} logged moves, {len(searched)} with a search; solved {len(solved)} "
      f"({len(solved) / max(1, len(searched)):.0%} of those)")
if solved:
    print(f"solve: mean {mean([r['solve']['ms'] for r in solved]):.0f} ms, {mean([r['solve']['n'] for r in solved]):.0f} particles "
          f"(belief {mean([r['particles'] for r in solved]):.0f}), {mean([r['solve']['nodes'] for r in solved]):.0f} nodes, "
          f"{mean([r['solve']['it'] for r in solved]):.0f} iterations | budget {mean([r['budget'] for r in solved]):.2f} s, "
          f"whole search {mean([r['ms'] for r in solved]):.0f} ms")
    cut = [r for r in solved if r["solve"]["n"] < min(64, r["particles"])]
    print(f"tree cut short of its particles in {len(cut)} of {len(solved)}")
unsolved = [r for r in searched if "solve" not in r]
if unsolved:
    print(f"unsolved searches: mean budget {mean([r['budget'] for r in unsolved]):.2f} s, mean particles {mean([r['particles'] for r in unsolved]):.0f}, "
          f"depth 0-1 in {sum((r.get('depth') or 0) <= 1 for r in unsolved)}")
