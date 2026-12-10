#!/usr/bin/env python3
"""What our bot's own log lines say about its moves on the arena host.

    arena-logs.py LOGS_DIR [LOCAL_MATCH_DIR ...]

LOGS_DIR holds the answers of ``/api/games/<id>/logs`` (the last 16 KiB of the bot's stderr: one
JSON line a move).  Prints how long the belief update and the search took, the search depth by
belief size, and how often the search was left with little of the move's allowance.  With local
match folders (replays whose ``privateDiagnostics`` keep the same lines) prints the same for them.
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path


def lines_of(text: str) -> list[dict]:
    rows = []
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith('{"move"'):
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue  # the first line of a tail is usually cut
    return rows


def quantiles(values: list[float], points=(0.1, 0.25, 0.5, 0.75, 0.9, 0.99)) -> str:
    if not values:
        return "-"
    ordered = sorted(values)
    return " / ".join(f"{ordered[min(len(ordered) - 1, int(p * len(ordered)))]:.0f}" for p in points)


def report(name: str, rows: list[dict]) -> None:
    print(f"\n================ {name}: {len(rows)} logged moves")
    if not rows:
        return
    print("belief update ms, 10/25/50/75/90/99%:", quantiles([row["belief_ms"] for row in rows]))
    print("search ms,        10/25/50/75/90/99%:", quantiles([row["ms"] for row in rows]))
    print("search budget ms, 10/25/50/75/90/99%:", quantiles([1000 * row["budget"] for row in rows]))
    bands = ((0, 200, "up to 200"), (200, 2000, "201-2000"), (2000, 20000, "2001-19999"), (20000, 10 ** 9, "20000+"))
    print("belief size      share   belief ms 50/90%   budget ms 50%   depth 1 / 2 / 3 / 4 / 5+        search under 1 s")
    for low, high, label in bands:
        part = [row for row in rows if low < row["particles"] <= high] if low else [row for row in rows if row["particles"] <= high]
        if not part:
            continue
        depth = [sum(row["depth"] == d for row in part) / len(part) for d in (1, 2, 3, 4)]
        deeper = sum(row["depth"] >= 5 for row in part) / len(part)
        belief = sorted(row["belief_ms"] for row in part)
        budget = sorted(1000 * row["budget"] for row in part)
        short = sum(row["budget"] < 1.0 for row in part) / len(part)
        print(f"{label:14s} {len(part) / len(rows):6.1%}   {belief[len(belief) // 2]:6.0f} / {belief[int(0.9 * len(belief))]:6.0f}   "
              f"{budget[len(budget) // 2]:8.0f}        {depth[0]:4.0%} /{depth[1]:4.0%} /{depth[2]:4.0%} /{depth[3]:4.0%} /{deeper:4.0%}       {short:5.1%}")
    print(f"degraded moves {sum(bool(row.get('degraded')) for row in rows) / len(rows):.2%}; "
          f"moves with a fallback so far {sum(row.get('fallbacks', 0) > 0 for row in rows)}; "
          f"nodes a second (median) {sorted(row['nodes'] / max(row['ms'], 1) * 1000 for row in rows)[len(rows) // 2] / 1e6:.2f}M; "
          f"peak rss {max(row.get('rss', 0) for row in rows)} MiB")


def main() -> int:
    rows = []
    for path in sorted(Path(sys.argv[1]).glob("*.json")):
        data = json.loads(path.read_text())
        if data.get("available") and data.get("stderr"):
            rows += lines_of(data["stderr"])
    report(f"arena host ({sys.argv[1]})", rows)
    for folder in sys.argv[2:]:
        rows = []
        for path in sorted(glob.glob(str(Path(folder) / "pair*.json"))):
            data = json.loads(Path(path).read_text())
            diagnostics = data.get("privateDiagnostics") or {}
            for side in ("white", "black"):
                text = (diagnostics.get(side) or {}).get("stderr") if isinstance(diagnostics.get(side), dict) else diagnostics.get(side)
                if isinstance(text, str):
                    rows += lines_of(text)
        report(f"local match {folder}", rows)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
