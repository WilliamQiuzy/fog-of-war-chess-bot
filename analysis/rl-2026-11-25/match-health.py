#!/usr/bin/env python3
"""Where a paired-colour match stands and whether both bots played as intended.

    python match-health.py MATCH_DIR [...]

Bot A's score with its standard error over colour-swapped pairs (complete pairs only), the Elo
difference that goes with it, and for each bot: failures, lines marked "problem", how deep and how
long it searched, lines written after a fallback, and how many of its move lines say the prior
came from a policy network ("pnet").  The referee keeps the last 16 KiB of a bot's diagnostics
(about 55 of its moves), so in long games the first moves are out of sight: the check is that
every line in sight carries the mark, with no problem line and no fallback.
Reads the replays, so it works while the match is still running.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import sys
from pathlib import Path


def bot_lines(replay: dict, bot: str) -> tuple[list[dict], int]:
    """The JSON lines ``bot`` ("A" or "B") wrote about its moves, and how many problem lines it wrote."""
    side = "white" if replay["white"] == bot else "black"
    lines, problems = [], 0
    for text in str(replay.get("privateDiagnostics", {}).get(side, "")).splitlines():
        problems += "problem" in text or "could not load" in text
        try:
            line = json.loads(text)
        except ValueError:
            continue
        if isinstance(line, dict) and "depth" in line:
            lines.append(line)
    return lines, problems


def health(lines: list[dict]) -> str:
    if not lines:
        return "no diagnostics"
    searched = [line for line in lines if line.get("nodes", 0) > 0]
    return (f"moves {len(lines):6d}  depth {statistics.fmean(line['depth'] for line in lines):5.2f}  "
            f"nodes {statistics.fmean(line['nodes'] for line in searched) if searched else 0:9.0f}  "
            f"ms {statistics.fmean(line.get('ms', 0.0) for line in lines):7.1f}  "
            f"belief ms {statistics.fmean(line.get('belief_ms', 0.0) for line in lines):6.1f}  "
            f"degraded {sum(bool(line.get('degraded')) for line in lines) / len(lines):.4f}  "
            f"fallbacks {sum(line.get('fallbacks', 0) > 0 for line in lines)}  "
            f"pnet {sum(line.get('pnet', 0) == 1 for line in lines)} of {len(lines)} lines in sight")


def read(folder: Path) -> None:
    points: dict[int, dict[bool, float]] = {}
    lines: dict[str, list[dict]] = {"A": [], "B": []}
    problems = {"A": 0, "B": 0}
    failures = {"A": 0, "B": 0}
    digests: set[tuple[bool, str]] = set()
    plies = []
    for path in sorted(folder.glob("pair*.json")):
        try:
            replay = json.loads(path.read_text())
        except ValueError:  # still being written
            continue
        a_white = path.stem.endswith("-aw")
        result = replay["result"]
        points.setdefault(int(path.stem[4:8]), {})[a_white] = 0.5 if result == "1/2-1/2" else float((result == "1-0") == a_white)
        moves = " ".join(frame["move"] for frame in replay["frames"][1:])
        digests.add((a_white, hashlib.sha256(moves.encode()).hexdigest()))
        plies.append(len(replay["frames"]) - 1)
        failed = replay.get("failedSide")
        if failed is not None:
            failures["A" if (failed == "white") == a_white else "B"] += 1
        for bot in "AB":
            own, bad = bot_lines(replay, bot)
            lines[bot].extend(own)
            problems[bot] += bad
    games = [value for pair in points.values() for value in pair.values()]
    if not games:
        print(f"{folder.name}: nothing yet")
        return
    pairs = [sum(pair.values()) / 2 for pair in points.values() if len(pair) == 2]
    wins, draws = sum(value == 1.0 for value in games), sum(value == 0.5 for value in games)
    print(f"{folder.name}: {len(games)} games (+{wins} ={draws} -{len(games) - wins - draws}), "
          f"A scores {sum(games) / len(games):.1%}; distinct games {len(digests)}; mean plies {statistics.fmean(plies):.0f}")
    if len(pairs) > 1:
        score = statistics.fmean(pairs)
        error = statistics.stdev(pairs) / math.sqrt(len(pairs))
        line = f"  over {len(pairs)} complete pairs: {score:.1%} +- {error:.1%}"
        if 0.0 < score < 1.0:
            elo = -400.0 * math.log10(1.0 / score - 1.0)
            line += f", Elo {elo:+.0f} +- {400.0 / math.log(10.0) * error / (score * (1.0 - score)):.0f}"
        print(line)
    white = [pair[True] for pair in points.values() if True in pair]
    black = [pair[False] for pair in points.values() if False in pair]
    print(f"  as White {statistics.fmean(white):.1%} of {len(white)}, as Black {statistics.fmean(black):.1%} of {len(black)}"
          if white and black else "  one colour only so far")
    for bot in "AB":
        print(f"  {bot}: failures {failures[bot]}  problem lines {problems[bot]}  {health(lines[bot])}")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        read(Path(name).expanduser())
