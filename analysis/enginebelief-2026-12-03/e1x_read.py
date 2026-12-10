#!/usr/bin/env python3
"""Read e1x.py's output: every selector against the move really played, by how the game stood.

    python e1x_read.py OUT_DIR [LARGE=0.15]

For each band of material (ahead 2+, level, behind 2+), each group of opponents (1850+, the
others) and a few cuts (weight of the true position in the belief, size of the belief): per
selector the mean loss of win probability a move, the moves that lose LARGE or more per 1000, and
against the played move — large errors fixed, kept and newly made, and the difference of the mean
loss with an interval from resampling whole games.  The veto forms keep the played move unless
Stockfish on 16 particles rates it a margin below its own pick.  Last: the pass marks set before
the run.  One-off analysis script.
"""
from __future__ import annotations

import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ARMS = ("own", "own16", "s16d8", "s16d8a", "s16d6", "s32d6", "s64d6", "s16d8c")
VETOES = (0.03, 0.05, 0.10, 0.15)
CAND_VETOES = (0.0, 0.03, 0.05, 0.10)   # the shippable form: among the search's own best six, against the replayed pick
RESAMPLES = 400


def load(folder: Path):
    games = json.loads((folder / "games.json").read_text())
    strong = set(games["strong"])
    rows = []
    for path in sorted(folder.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            row = json.loads(line)
            row["strong"] = row["id"] in strong
            rows.append(row)
    return rows, games


def loss_of(row: dict, arm: str) -> float | None:
    """Loss of win probability of the arm's move at this decision (None: no pick or no judgement)."""
    if arm == "actual":
        after = row["actual_after"]
    elif arm.startswith("cveto"):
        margin = float(arm[5:])
        pick, mine = row.get("v8_cand"), row.get("v8_own")
        switch = pick is not None and mine is not None and pick - mine >= margin and "s16d8c" in row["after"]
        after = row["after"]["s16d8c"] if switch else row["after"].get("own")
    elif arm.startswith("veto"):
        margin = float(arm[4:])
        pick, mine = row.get("v8_pick"), row.get("v8_actual")
        switch = pick is not None and mine is not None and pick - mine >= margin and "s16d8" in row["after"]
        after = row["after"]["s16d8"] if switch else row["actual_after"]
    else:
        after = row["after"].get(arm)
    if after is None or after[0] is None:
        return None
    return row["before"] - after[0]


def interval(pairs_by_game: dict[str, list[float]], rng: random.Random) -> tuple[float, float]:
    ids = list(pairs_by_game)
    means = []
    for _ in range(RESAMPLES):
        total = count = 0.0
        for game in rng.choices(ids, k=len(ids)):
            total += sum(pairs_by_game[game])
            count += len(pairs_by_game[game])
        means.append(total / max(count, 1.0))
    means.sort()
    return means[int(0.025 * RESAMPLES)], means[int(0.975 * RESAMPLES) - 1]


def table(name: str, rows: list[dict], large: float, rng: random.Random) -> dict[str, tuple[int, int, int, int]]:
    out = {}
    if len(rows) < 30:
        return out
    print(f"\n--- {name}: {len(rows)} decisions in {len({r['id'] for r in rows})} games")
    print("    selector     n   same move | mean loss  large /1000 | against the played move: fixed  kept  new   mean difference (95%)")
    for arm in ("actual",) + ARMS + tuple(f"veto{m}" for m in VETOES) + tuple(f"cveto{m}" for m in CAND_VETOES):
        pairs = [(loss_of(r, arm), loss_of(r, "actual"), r) for r in rows]
        pairs = [(a, b, r) for a, b, r in pairs if a is not None and b is not None]
        if not pairs:
            continue
        n = len(pairs)
        mean = sum(a for a, _, _ in pairs) / n
        big = sum(a >= large for a, _, _ in pairs)
        if arm == "actual":
            print(f"    {arm:10s} {n:5d}             |  {100 * mean:5.2f}%    {1000 * big / n:6.1f}   |")
            continue
        same = sum((r["picks"].get(arm) == r["actual"]) if "veto" not in arm else (a == b) for a, b, r in pairs) / n
        fixed = sum(b >= large > a for a, b, _ in pairs)
        kept = sum(b >= large and a >= large for a, b, _ in pairs)
        new = sum(a >= large > b for a, b, _ in pairs)
        by_game = defaultdict(list)
        for a, b, r in pairs:
            by_game[r["id"]].append(a - b)
        low, high = interval(by_game, rng)
        print(f"    {arm:10s} {n:5d}    {same:4.0%}     |  {100 * mean:5.2f}%    {1000 * big / n:6.1f}   |"
              f"                 {fixed:4d}  {kept:4d} {new:4d}   {100 * (mean - sum(b for _, b, _ in pairs) / n):+5.2f}% ({100 * low:+.2f}..{100 * high:+.2f})")
        out[arm] = (fixed, kept, new, sum(b >= large for _, b, _ in pairs))
    return out


def main() -> None:
    folder = Path(sys.argv[1])
    large = float(sys.argv[2]) if len(sys.argv) > 2 else 0.15
    rows, games = load(folder)
    rng = random.Random(5)
    print(f"{len(rows)} decisions of {len({r['id'] for r in rows})} games ({len(games['strong'])} listed against 1850+, {len(games['mid'])} against the others);"
          f" large = {large:.2f} of win probability; engine {games.get('stockfish')}")
    bands = (("ahead 2+", lambda r: r["mat"] >= 2), ("level", lambda r: -1 <= r["mat"] <= 1), ("behind 2+", lambda r: r["mat"] <= -2))
    marks = {}
    for band, test in bands:
        sub = [r for r in rows if test(r)]
        marks[band] = table(band, sub, large, rng)
        table(f"{band}, opponents 1850+", [r for r in sub if r["strong"]], large, rng)
        table(f"{band}, the other opponents", [r for r in sub if not r["strong"]], large, rng)
        if band != "behind 2+":
            table(f"{band}, true position under 1% of the belief", [r for r in sub if r["truth"] < 0.01], large, rng)
            table(f"{band}, true position 1-50%", [r for r in sub if 0.01 <= r["truth"] < 0.5], large, rng)
            table(f"{band}, true position 50%+", [r for r in sub if r["truth"] >= 0.5], large, rng)
            table(f"{band}, belief of 200 particles or fewer", [r for r in sub if r["particles"] <= 200], large, rng)
            table(f"{band}, belief of 201-2000", [r for r in sub if 200 < r["particles"] <= 2000], large, rng)
            table(f"{band}, belief over 2000", [r for r in sub if r["particles"] > 2000], large, rng)
    print("\n=== the marks set before the run (large errors against the played move)")
    for arm in ARMS + tuple(f"veto{m}" for m in VETOES) + tuple(f"cveto{m}" for m in CAND_VETOES):
        line = []
        verdict = []
        for band, need in (("ahead 2+", 0.40), ("level", 0.25)):
            got = marks.get(band, {}).get(arm)
            if not got:
                continue
            fixed, kept, new, played = got
            cut = (fixed - new) / max(played, 1)
            line.append(f"{band}: {played} -> {played - fixed + new} ({-cut:+.0%}; fixed {fixed}, new {new})")
            verdict.append(cut >= need and (band != "ahead 2+" or new * 5 <= fixed))
        if line:
            print(f"    {arm:10s} " + " | ".join(line) + ("  => PASS" if verdict and all(verdict) and len(verdict) == 2 else "  => under the mark"))


if __name__ == "__main__":
    main()
