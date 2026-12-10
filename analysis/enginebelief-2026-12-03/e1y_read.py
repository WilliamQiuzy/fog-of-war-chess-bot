#!/usr/bin/env python3
"""Read e1y.py's output: the shipped adviser's settings against the replayed search's own pick.

    PYTHONPATH=~/fow-sprint/repo python e1y_read.py OUT_DIR [LARGE=0.15]

A setting is a call of e1y.py (a: 6 candidates x 16 particles x 20000 nodes, b: 12 x 32 x 20000,
c: 6 x 16 x 5000), how many of its particles are used, the aversion of the average and the margin
by which the engine's best must stand above the search's pick to replace it -- worked out with
the shipped functions (engine_adviser.weighted_values, search_bot.overrule).  Per band of material:
how often the pick is replaced, the mean loss of win probability a move (judge: Stockfish depth 10
on the true board), the difference to the search's pick with an interval from resampling whole
games, and the pick's large errors fixed and new ones made.  Then the same against the move really
played, as the marks of the phase were worded.  One-off analysis script.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from sprint.bot.engine_adviser import weighted_values
from sprint.bot.search_bot import overrule

USES = {"a": (6, (8, 16)), "b": (12, (16, 32)), "c": (6, (16,))}   # call -> candidates, particle counts tried
AVERSIONS = (0.0, 1.5, 3.0, 6.0)
VETOES = (0.0, 0.02, 0.03, 0.05, 0.10)
RESAMPLES = 400
BANDS = (("ahead 2+", lambda r: r["mat"] >= 2), ("level", lambda r: -1 <= r["mat"] <= 1), ("behind 2+", lambda r: r["mat"] <= -2))


def load(folder: Path) -> list[dict]:
    rows = []
    for path in sorted(folder.glob("*.jsonl")):
        rows += [json.loads(line) for line in path.read_text().splitlines()]
    return rows


def loss(row: dict, uci: str) -> float | None:
    after = row["judged"].get(uci)
    return None if after is None or after[0] is None else row["before"] - after[0]


def played(row: dict, call: str, particles: int, aversion: float, veto: float) -> str:
    """The move the bot would send with this setting (the search's pick where the adviser has no say)."""
    asked = row["calls"].get(call)
    if asked is None:
        return row["pick"]
    values = weighted_values([(w, v) for w, v in asked["rows"][:particles]], aversion)
    return overrule(row["pick"], asked["cands"], values, veto)[0]


def interval(diffs: dict[str, list[float]], rng: np.random.Generator) -> tuple[float, float]:
    sums = np.array([sum(v) for v in diffs.values()])
    counts = np.array([len(v) for v in diffs.values()], dtype=float)
    index = rng.integers(0, len(sums), size=(RESAMPLES, len(sums)))
    means = np.sort(sums[index].sum(axis=1) / np.maximum(counts[index].sum(axis=1), 1.0))
    return float(means[int(0.025 * RESAMPLES)]), float(means[int(0.975 * RESAMPLES) - 1])


def measure(rows: list[dict], moves: list[str], base: str, large: float, rng: np.random.Generator) -> dict | None:
    pairs = [(loss(r, m), loss(r, r[base]), r) for r, m in zip(rows, moves)]
    pairs = [(a, b, r) for a, b, r in pairs if a is not None and b is not None]
    if not pairs:
        return None
    by_game = defaultdict(list)
    for a, b, r in pairs:
        by_game[r["id"]].append(a - b)
    low, high = interval(by_game, rng)
    n = len(pairs)
    return {"n": n, "mean": sum(a for a, _, _ in pairs) / n, "base": sum(b for _, b, _ in pairs) / n, "low": low, "high": high,
            "fixed": sum(b >= large > a for a, b, _ in pairs), "kept": sum(a >= large and b >= large for a, b, _ in pairs),
            "new": sum(a >= large > b for a, b, _ in pairs), "was": sum(b >= large for _, b, _ in pairs)}


def main() -> None:
    folder = Path(sys.argv[1])
    large = float(sys.argv[2]) if len(sys.argv) > 2 else 0.15
    rows = load(folder)
    rng = np.random.default_rng(5)
    print(f"{len(rows)} decisions of {len({r['id'] for r in rows})} games; large = {large:.2f} of win probability")
    for call, (cands, _) in USES.items():
        asked = [r["calls"][call] for r in rows if call in r["calls"]]
        if asked:
            ms = sorted(a["ms"] for a in asked)
            print(f"  call {call}: {cands} candidates asked for, {sum(len(a['cands']) for a in asked) / len(asked):.1f} there; advice at {len(asked)} decisions;"
                  f" ms median {ms[len(ms) // 2]}, 90% {ms[int(0.9 * len(ms))]}, worst {ms[-1]}; particles used {sum(len(a['rows']) for a in asked) / len(asked):.1f};"
                  f" weight covered {sum(a['cov'] for a in asked) / len(asked):.2f}")
    settings = [(call, particles, aversion, veto) for call, (_, counts) in USES.items() for particles in counts
                for aversion in AVERSIONS for veto in VETOES]
    summary = defaultdict(dict)
    for band, test in BANDS:
        sub = [r for r in rows if test(r)]
        if len(sub) < 30:
            continue
        own = measure(sub, [r["pick"] for r in sub], "actual", large, rng)
        big = sum((loss(r, r["pick"]) or 0.0) >= large for r in sub)
        print(f"\n--- {band}: {len(sub)} decisions in {len({r['id'] for r in sub})} games; the replayed pick loses {100 * own['mean']:.2f}% a move"
              f" (the move played {100 * own['base']:.2f}%) and makes {big} large errors")
        print("    call particles aversion margin | replaced  mean loss | against the pick: fixed kept new   difference (95%)        | against the move played: was -> now (fixed, new)")
        for setting in settings:
            moves = [played(r, *setting) for r in sub]
            pick = measure(sub, moves, "pick", large, rng)
            real = measure(sub, moves, "actual", large, rng)
            if pick is None or real is None:
                continue
            replaced = sum(m != r["pick"] for m, r in zip(moves, sub)) / len(sub)
            summary[setting][band] = (pick, real, replaced)
            call, particles, aversion, veto = setting
            print(f"    {call}    {particles:3d}      {aversion:3.1f}     {veto:4.2f}  |  {replaced:5.1%}    {100 * pick['mean']:5.2f}%   |"
                  f"            {pick['fixed']:4d} {pick['kept']:4d} {pick['new']:4d}   {100 * (pick['mean'] - pick['base']):+5.2f}% ({100 * pick['low']:+.2f}..{100 * pick['high']:+.2f})  |"
                  f"   {real['was']:4d} -> {real['was'] - real['fixed'] + real['new']:4d} ({real['fixed']}, {real['new']})")
    print("\n=== the settings by what they take off the pick's large errors, ahead 2+ and level together (net = fixed - new)")
    ranked = []
    for setting, bands in summary.items():
        if "ahead 2+" in bands and "level" in bands:
            ahead, level = bands["ahead 2+"][0], bands["level"][0]
            ranked.append((ahead["fixed"] - ahead["new"] + level["fixed"] - level["new"], setting))
    for net, setting in sorted(ranked, reverse=True)[:25]:
        call, particles, aversion, veto = setting
        text = []
        for band in ("ahead 2+", "level", "behind 2+"):
            if band in summary[setting]:
                pick, real, replaced = summary[setting][band]
                cut = (real["fixed"] - real["new"]) / max(real["was"], 1)
                text.append(f"{band}: net {pick['fixed'] - pick['new']:+d} of {pick['was']} (new {pick['new']}), {100 * (pick['mean'] - pick['base']):+.2f}%, played {-cut:+.0%}")
        print(f"    {call} {particles:2d} a={aversion:3.1f} m={veto:4.2f}  net {net:+4d} | " + " | ".join(text))


if __name__ == "__main__":
    main()
