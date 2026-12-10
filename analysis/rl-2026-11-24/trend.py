#!/usr/bin/env python3
"""Not part of the pass mark: the slope of the judge's Elo against training hours, by weighted least squares.

    python trend.py RUN [--from-version 100]

For each mode: the fitted Elo gain per training hour over the snapshots from ``--from-version`` on
(default: all but the starting policy), with its standard error from the readings' own errors.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def fit(points: list[tuple[float, float, float]]) -> tuple[float, float]:
    """Slope and its standard error of y on x, each point weighted by 1 / error^2."""
    weights = [1.0 / error ** 2 for _, _, error in points]
    total = sum(weights)
    mean_x = sum(w * x for w, (x, _, _) in zip(weights, points)) / total
    mean_y = sum(w * y for w, (_, y, _) in zip(weights, points)) / total
    spread = sum(w * (x - mean_x) ** 2 for w, (x, _, _) in zip(weights, points))
    slope = sum(w * (x - mean_x) * (y - mean_y) for w, (x, y, _) in zip(weights, points)) / spread
    return slope, math.sqrt(1.0 / spread)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--from-version", type=int, default=1)
    args = parser.parse_args()
    run = args.run.expanduser()
    hours = {0: 0.0}
    for line in (run / "metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        hours.setdefault(int(row["version"]), float(row["hours"]))
    judged = [json.loads(line) for line in (run / "judge.jsonl").read_text().splitlines()]
    for mode in sorted({row["mode"] for row in judged}):
        points = [(hours[row["version"]], row["elo"], row["elo_se"]) for row in judged
                  if row["mode"] == mode and row["version"] >= args.from_version]
        if len(points) < 3:
            print(f"{mode}: too few snapshots")
            continue
        slope, error = fit(points)
        mean = sum(y / e ** 2 for _, y, e in points) / sum(1 / e ** 2 for _, _, e in points)
        chi = sum(((y - mean) / e) ** 2 for _, y, e in points)
        print(f"{mode}: {len(points)} snapshots from version {args.from_version}: slope {slope:+.0f} +- {error:.0f} Elo "
              f"an hour; weighted mean {mean:+.0f}; chi-square about a flat line {chi:.1f} on {len(points) - 1} df")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
