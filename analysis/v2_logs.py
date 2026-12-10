"""Per-match log digest: memory, time, clock, fallbacks, problems for each search-type side."""
import json, statistics, sys
from pathlib import Path

def wilson(wins, n, z=1.96):
    p = wins / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return round(centre - half, 3), round(centre + half, 3)

root = Path(sys.argv[1])
for name in sys.argv[2:]:
    games = [json.loads(line) for line in (root / name / "games.jsonl").read_text().splitlines()]
    summary = json.loads((root / name / "summary.json").read_text())
    o = summary["overall"]
    points = o["wins"] + 0.5 * o["draws"]
    print(f"== {name}: {points}/{o['games']} distinct={summary['distinct_games']} wilson={wilson(points, o['games'])}")
    white_wins = sum(1 for g in games if g["result"] == "1-0")
    print(f"   white won {white_wins}/{len(games)}; plies min/median/max = "
          f"{min(g['plies'] for g in games)}/{statistics.median(g['plies'] for g in games)}/{max(g['plies'] for g in games)}")
    for label in ("a", "b"):
        rss, ms, clocks, particles, depth = [], [], [], [], []
        fallbacks = problems = degraded = lines_total = 0
        for path in sorted((root / name).glob("pair*.json")):
            replay = json.loads(path.read_text())
            a_white = path.stem.endswith("aw")
            side = "white" if (label == "a") == a_white else "black"
            text = replay.get("privateDiagnostics", {}).get(side, "")
            game_fallbacks = 0
            for line in text.splitlines():
                if "problem" in line or line.startswith("[protocol]"):
                    problems += 1
                if not (line.startswith("{") and line.endswith("}")):
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                lines_total += 1
                if "rss" in row: rss.append(row["rss"])
                ms.append(row.get("ms", 0.0)); clocks.append(row.get("clock", 0.0))
                particles.append(row.get("particles", 0)); depth.append(row.get("depth", 0))
                degraded += bool(row.get("degraded"))
                game_fallbacks = max(game_fallbacks, int(row.get("fallbacks", 0)))
            fallbacks += game_fallbacks
        if not lines_total:
            print(f"   {label}: no search log"); continue
        few = sum(1 for p in particles if p <= 5) / len(particles)
        print(f"   {label}: lines={lines_total} rss max={max(rss) if rss else None} MiB "
              f"ms median/max={statistics.median(ms):.0f}/{max(ms):.0f} clock min={min(clocks):.1f} "
              f"particles median={statistics.median(particles)} <=5: {few:.0%} depth median={statistics.median(depth)} "
              f"degraded={degraded} fallbacks={fallbacks} problems={problems}")
