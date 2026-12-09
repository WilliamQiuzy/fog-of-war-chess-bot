#!/usr/bin/env python3
"""Read a run: the judge's curves against training time, and the verdict against a pass mark fixed beforehand.

    python -m sprint.rl.report --run ~/fow-sprint/runs/rl-a --mark 100

The run passes when, in the judge's greedy mode (how a policy would be used), its last judged
snapshot stands at least ``--mark`` Elo above the starting policy and above the snapshot judged
before it (still rising).  The sampled mode is printed next to it and does not decide.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

DECIDING_MODE = "greedy"


def read_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def hours_by_version(metrics: list[dict]) -> dict[int, float]:
    """Training hours at which each policy version was first published."""
    first: dict[int, float] = {0: 0.0}
    for row in metrics:
        first.setdefault(int(row["version"]), float(row["hours"]))
    return first


def verdict(judged: list[dict], mark: float) -> dict:
    """Gain of the last judged snapshot over the first, its standard error, and whether the mark is met."""
    ordered = sorted(judged, key=lambda row: row["version"])
    if len(ordered) < 2:
        return {"passed": False, "reason": "fewer than two judged snapshots"}
    first, last, before = ordered[0], ordered[-1], ordered[-2]
    gain = last["elo"] - first["elo"]
    error = math.hypot(last["elo_se"], first["elo_se"])
    rising = last["elo"] > before["elo"] if len(ordered) > 2 else True
    return {"gain": round(gain, 1), "gain_se": round(error, 1), "rising": rising,
            "passed": bool(gain >= mark and rising),
            "reason": f"gain {gain:+.0f} +- {error:.0f} Elo against a mark of {mark:+.0f}; "
                      f"last snapshot {'above' if rising else 'not above'} the one before"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--mark", type=float, default=100.0)
    args = parser.parse_args(argv)
    run = args.run.expanduser()
    metrics, judged = read_lines(run / "metrics.jsonl"), read_lines(run / "judge.jsonl")
    hours = hours_by_version(metrics)
    write = sys.stdout.write
    if metrics:
        last = metrics[-1]
        rows, games = sum(row["rows"] for row in metrics), sum(row["games"] for row in metrics)
        write(f"training: {last['iteration']} iterations, version {last['version']}, {last['hours']:.2f} h, "
              f"{rows / 1e6:.1f}M rows, {games / 1e3:.0f}k games\n")
    for mode in sorted({row["mode"] for row in judged}):
        chosen = sorted((row for row in judged if row["mode"] == mode), key=lambda item: item["version"])
        write(f"{mode}:\nversion  hours  games  score          Elo vs judge\n")
        for row in chosen:
            when = hours.get(row["version"], float("nan"))
            write(f"{row['version']:7d}  {when:5.2f}  {row['games']:5d}  {100 * row['score']:5.1f}% +- "
                  f"{100 * row['score_se']:4.1f}%  {row['elo']:+7.0f} +- {row['elo_se']:.0f}\n")
        outcome = verdict(chosen, args.mark)
        decides = "verdict" if mode == DECIDING_MODE else "for information"
        write(f"{decides}: {'PASS' if outcome['passed'] else 'FAIL'} ({outcome['reason']})\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
