#!/usr/bin/env python3
"""How deep and how fast each bot of a local-arena match searched, from the log tails kept in the replays.

    python match-depth.py MATCH_DIR [...]

The referee keeps the last 16 KiB of a bot's log, one JSON line a move, so long games show their
later moves only.  Per bot (A, B): moves in sight, mean depth, share of moves at depth 2 or less,
median nodes and particles, median seconds of the belief update.  One-off analysis script.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

FIELDS = ("depth", "nodes", "particles", "belief_ms", "ms")


def read(folder: Path) -> None:
    seen: dict[str, dict[str, list[float]]] = {bot: {field: [] for field in FIELDS} for bot in "AB"}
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
                if isinstance(line, dict) and "depth" in line:
                    for field in FIELDS:
                        if isinstance(line.get(field), (int, float)):
                            seen[bot][field].append(float(line[field]))
    print(folder.name)
    for bot, fields in seen.items():
        depth = fields["depth"]
        if not depth:
            print(f"  {bot}: no log lines in sight")
            continue
        parts = [f"{len(depth)} moves", f"mean depth {statistics.fmean(depth):.2f}",
                 f"depth <= 2 in {sum(value <= 2 for value in depth) / len(depth):.0%}"]
        parts += [f"median {field} {statistics.median(fields[field]):.0f}" for field in FIELDS[1:] if fields[field]]
        print(f"  {bot}: " + ", ".join(parts))


if __name__ == "__main__":
    for name in sys.argv[1:]:
        read(Path(name).expanduser())
