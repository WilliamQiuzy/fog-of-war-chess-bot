#!/usr/bin/env python3
"""The judge bot's own health in a run's judging games: how deep it searched and how long it took.

    python judge-health.py RUN

One line per judged snapshot and mode: games read, the judge bot's moves, mean and median search
depth, mean milliseconds a move, mean belief milliseconds, and the share of moves marked degraded.
The judge bot is player B in every game; its diagnostics are the JSON lines it wrote to stderr.
"""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path


def judge_lines(replay: dict) -> list[dict]:
    side = "white" if replay["white"] == "B" else "black"
    lines = []
    for text in str(replay.get("privateDiagnostics", {}).get(side, "")).splitlines():
        try:
            line = json.loads(text)
        except ValueError:
            continue
        if isinstance(line, dict) and "depth" in line:
            lines.append(line)
    return lines


def main(run: Path) -> int:
    for folder in sorted(path for path in (run / "judge").iterdir() if path.is_dir()):
        games, lines = 0, []
        for path in sorted(folder.glob("pair*.json")):
            try:
                replay = json.loads(path.read_text())
            except ValueError:  # still being written
                continue
            games += 1
            lines.extend(judge_lines(replay))
        if not lines:
            print(f"{folder.name:28s} games {games:4d}  no diagnostics")
            continue
        depth = [line["depth"] for line in lines]
        searched = [line for line in lines if line.get("nodes", 0) > 0]
        print(f"{folder.name:28s} games {games:4d}  moves {len(lines):6d}  depth mean {statistics.fmean(depth):5.2f} "
              f"median {statistics.median(depth):4.1f}  ms {statistics.fmean(line.get('ms', 0.0) for line in lines):7.1f}  "
              f"belief ms {statistics.fmean(line.get('belief_ms', 0.0) for line in lines):6.1f}  "
              f"nodes {statistics.fmean(line.get('nodes', 0) for line in searched) if searched else 0:9.0f}  "
              f"degraded {sum(bool(line.get('degraded')) for line in lines) / len(lines):.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1]).expanduser()))
