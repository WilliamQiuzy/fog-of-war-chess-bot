#!/usr/bin/env python3
"""Search depth of each bot of a local-arena match by how many particles the move had to cover.

    python depth-by-particles.py MATCH_DIR [...]

From the log tails in the replays (the last 16 KiB a bot wrote).  Per band of particles: moves in
sight, mean depth and the share of moves that ended at depth 2 or less, for A and for B.  Shows
where a slower evaluation costs depth that matters.  One-off analysis script.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

BANDS = (100, 300, 1000, 3000, 10000, 10**9)


def read(folder: Path) -> None:
    seen: dict[str, dict[int, list[float]]] = {bot: {band: [] for band in BANDS} for bot in "AB"}
    for path in sorted(folder.glob("pair*.json")):
        try:
            replay = json.loads(path.read_text())
        except ValueError:
            continue
        a_white = path.stem.endswith("-aw")
        for side in ("white", "black"):
            bot = "A" if (side == "white") == a_white else "B"
            for text in str(replay.get("privateDiagnostics", {}).get(side, "")).splitlines():
                try:
                    line = json.loads(text)
                except ValueError:
                    continue
                if isinstance(line, dict) and "depth" in line and "particles" in line:
                    band = next(limit for limit in BANDS if line["particles"] <= limit)
                    seen[bot][band].append(float(line["depth"]))
    print(folder.name)
    print("  particles up to   moves A / B     mean depth A / B   depth <= 2 A / B")
    for band in BANDS:
        a, b = seen["A"][band], seen["B"][band]
        if a and b:
            print(f"  {band if band < 10**9 else 'more':>15}   {len(a):6d} {len(b):6d}     {statistics.fmean(a):5.2f} {statistics.fmean(b):5.2f}"
                  f"        {sum(d <= 2 for d in a) / len(a):4.0%} {sum(d <= 2 for d in b) / len(b):4.0%}")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        read(Path(name).expanduser())
