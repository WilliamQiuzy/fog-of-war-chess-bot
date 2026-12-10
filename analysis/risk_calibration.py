"""Is the engine's own estimate of losing at once (p_loss) honest?  All logged moves, hybrid-vs-hybrid games."""
import json, sys
from collections import defaultdict
from pathlib import Path

root = Path(sys.argv[1])
BANDS = ((0.0, 0.005), (0.005, 0.02), (0.02, 0.05), (0.05, 0.1), (0.1, 0.2), (0.2, 0.4), (0.4, 0.7), (0.7, 1.01))
moves, lost, said = defaultdict(int), defaultdict(int), defaultdict(float)
fine_then_dead = total_losses = 0
value_at_death = defaultdict(int)
for name in sys.argv[2:]:
    for path in sorted((root / name).glob("pair*.json")):
        replay = json.loads(path.read_text())
        loser = {"1-0": "black", "0-1": "white"}.get(replay["result"])
        for side, text in replay["privateDiagnostics"].items():
            rows = []
            for line in text.splitlines():
                if line.startswith("{") and line.endswith("}"):
                    try:
                        rows.append(json.loads(line))
                    except ValueError:
                        pass
            for index, row in enumerate(rows):
                fatal = side == loser and index == len(rows) - 1
                p = float(row.get("p_loss", 0.0))
                band = next(b for b in BANDS if b[0] <= p < b[1])
                moves[band] += 1; lost[band] += fatal; said[band] += p
                if fatal:
                    total_losses += 1
                    value = float(row.get("value", 0.0))
                    value_at_death["value>=0" if value >= 0 else "-0.3..0" if value >= -0.3 else "-0.7..-0.3" if value >= -0.7 else "<-0.7"] += 1
                    fine_then_dead += value >= -0.3 and p < 0.1
print("p_loss band      moves   engine said   actually lost at once")
for band in BANDS:
    if moves[band]:
        print(f"{band[0]:.3f}-{min(band[1], 1.0):.3f}  {moves[band]:7d}   {said[band] / moves[band]:9.3f}   {lost[band] / moves[band]:9.3f}  ({lost[band]})")
print("losses:", total_losses, "| search value at the fatal move:", dict(value_at_death))
print("lost while rating itself fine (value >= -0.3 and p_loss < 0.1):", fine_then_dead)
