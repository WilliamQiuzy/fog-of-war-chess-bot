#!/usr/bin/env python3
"""The second round's pass mark: the slope of the judge's greedy Elo against training hours.

    python slope.py RUN [--mark 20] [--from-version 0]

Weighted least squares over every judged snapshot from ``--from-version`` on, each reading
weighted by 1 / error^2.  The slope's standard error is widened by the readings' scatter about the
fitted line when that exceeds their own errors (factor sqrt(chi-square / df) if above 1).  The
run passes when the slope is at least ``--mark`` Elo an hour and at least two widened standard
errors above zero.  Also printed, not part of the mark: the weighted mean reading of the first and
of the last hour of training.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

MODE = "greedy"


def fit(points: list[tuple[float, float, float]]) -> dict[str, float]:
    """Weighted line through (hours, Elo, error) points: slope, its error, and the scatter about the line."""
    weights = [1.0 / error ** 2 for _, _, error in points]
    total = sum(weights)
    mean_x = sum(w * x for w, (x, _, _) in zip(weights, points)) / total
    mean_y = sum(w * y for w, (_, y, _) in zip(weights, points)) / total
    spread = sum(w * (x - mean_x) ** 2 for w, (x, _, _) in zip(weights, points))
    slope = sum(w * (x - mean_x) * (y - mean_y) for w, (x, y, _) in zip(weights, points)) / spread
    chi = sum(w * (y - mean_y - slope * (x - mean_x)) ** 2 for w, (x, y, _) in zip(weights, points))
    df = len(points) - 2
    widen = math.sqrt(chi / df) if df > 0 and chi > df else 1.0
    return {"slope": slope, "error": math.sqrt(1.0 / spread), "widened": math.sqrt(1.0 / spread) * widen,
            "chi": chi, "df": df, "intercept": mean_y - slope * mean_x}


def pooled(points: list[tuple[float, float, float]]) -> tuple[float, float] | None:
    if not points:
        return None
    total = sum(1.0 / error ** 2 for _, _, error in points)
    return sum(y / error ** 2 for _, y, error in points) / total, math.sqrt(1.0 / total)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", type=Path)
    parser.add_argument("--mark", type=float, default=20.0)
    parser.add_argument("--from-version", type=int, default=0)
    args = parser.parse_args()
    run = args.run.expanduser()
    hours = {0: 0.0}
    for line in (run / "metrics.jsonl").read_text().splitlines():
        row = json.loads(line)
        hours.setdefault(int(row["version"]), float(row["hours"]))
    judged = sorted((json.loads(line) for line in (run / "judge.jsonl").read_text().splitlines()),
                    key=lambda row: row["version"])
    points = [(hours[row["version"]], row["elo"], row["elo_se"]) for row in judged
              if row["mode"] == MODE and row["version"] >= args.from_version]
    for row in judged:
        if row["mode"] == MODE:
            print(f"version {row['version']:4d}  {hours[row['version']]:5.2f} h  {row['games']:4d} games  "
                  f"{100 * row['score']:5.1f}% +- {100 * row['score_se']:4.1f}%  Elo {row['elo']:+7.0f} +- {row['elo_se']:.0f}")
    if len(points) < 3:
        print("too few judged snapshots for a slope")
        return 1
    line = fit(points)
    last = max(x for x, _, _ in points)
    print(f"{len(points)} snapshots: slope {line['slope']:+.1f} +- {line['error']:.1f} Elo an hour "
          f"(+- {line['widened']:.1f} with the scatter: chi-square {line['chi']:.1f} on {line['df']} df); "
          f"line starts at {line['intercept']:+.0f}")
    for label, chosen in (("first hour", [p for p in points if p[0] <= 1.0]),
                          ("last hour", [p for p in points if p[0] >= last - 1.0])):
        window = pooled(chosen)
        if window is not None:
            print(f"  {label}: {len(chosen)} readings, weighted mean {window[0]:+.0f} +- {window[1]:.0f}")
    passed = line["slope"] >= args.mark and line["slope"] >= 2.0 * line["widened"]
    print(f"verdict: {'PASS' if passed else 'FAIL'} (slope {line['slope']:+.1f} against a mark of {args.mark:+.0f} "
          f"an hour; two standard errors are {2.0 * line['widened']:.1f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
