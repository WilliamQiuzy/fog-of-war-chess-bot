#!/usr/bin/env python3
"""Bot A's score in a paired match of the local arena, with an error that knows the games are not independent.

    python match-score.py MATCH_DIR [...]

Both bots open from a book, and within a book line the same bots replay much the same game, so a
match is some ninety lines rather than a thousand games: the error is computed over lines (the
games sharing White's first two moves), as the spread of each line's share of A's surplus.  Also
printed: the plain error for comparison, A's score by colour, draws, endings, failures and the
lowest clock of each bot.  Reads the replays (pairNNNNN-aw.json: A is White, -ab: A is Black), so
it works while the match is still running.  One-off analysis script, not repository code.
"""
from __future__ import annotations

import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path


def a_points(result: str, a_white: bool) -> float:
    if result == "1/2-1/2":
        return 0.5
    return float((result == "1-0") == a_white)


def elo(score: float) -> float:
    return -400.0 * math.log10(1.0 / score - 1.0)


def read(folder: Path) -> None:
    lines: dict[str, list[float]] = defaultdict(list)
    by_colour: dict[bool, list[float]] = {True: [], False: []}
    reasons: Counter[str] = Counter()
    failures: Counter[str] = Counter()
    low = {"A": math.inf, "B": math.inf}
    for path in sorted(folder.glob("pair*.json")):
        try:
            replay = json.loads(path.read_text())
        except ValueError:  # still being written
            continue
        frames = replay["frames"]
        moves = [frame["move"] for frame in frames[1:]]
        if len(moves) < 3:
            continue
        a_white = path.stem.endswith("-aw")
        score = a_points(replay["result"], a_white)
        lines[f"{moves[0]} {moves[2]}"].append(score)
        by_colour[a_white].append(score)
        reasons[replay["reason"]] += 1
        failed = replay.get("failedSide")
        if failed is not None:
            failures["A" if (failed == "white") == a_white else "B"] += 1
        for frame in frames:
            low["A"] = min(low["A"], frame["clocks"][0 if a_white else 1])
            low["B"] = min(low["B"], frame["clocks"][1 if a_white else 0])
    scores = [score for line in lines.values() for score in line]
    if len(scores) < 2 or len(lines) < 2:
        print(f"{folder.name}: too few games yet")
        return
    mean = statistics.fmean(scores)
    plain = statistics.stdev(scores) / math.sqrt(len(scores))
    surplus = [sum(score - mean for score in line) / len(scores) for line in lines.values()]
    clustered = math.sqrt(len(lines) / (len(lines) - 1) * sum(value * value for value in surplus))
    slope = 400.0 / math.log(10.0) / (mean * (1.0 - mean)) if 0.0 < mean < 1.0 else float("nan")
    draws = sum(score == 0.5 for score in scores)
    print(f"{folder.name}: {len(scores)} games in {len(lines)} lines, A {mean:.1%} +- {clustered:.1%} by line "
          f"(+- {plain:.1%} as if independent), {draws} draws")
    if 0.0 < mean < 1.0:
        print(f"  Elo {elo(mean):+.0f} +- {slope * clustered:.0f}; {(mean - 0.5) / clustered:+.1f} standard errors from level")
    print("  A as White {:.1%} of {}, as Black {:.1%} of {}".format(
        statistics.fmean(by_colour[True]), len(by_colour[True]), statistics.fmean(by_colour[False]), len(by_colour[False])))
    print(f"  endings {dict(reasons.most_common())}; failures {dict(failures) or 'none'}; "
          f"lowest clock A {low['A']:.1f} s, B {low['B']:.1f} s")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        read(Path(name).expanduser())
