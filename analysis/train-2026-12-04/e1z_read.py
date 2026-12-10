#!/usr/bin/env python3
"""Read e1z.py: does the truth head, as a second opinion, play better than the live bot (v12) on the same decisions?

    PYTHONPATH=~/fow-sprint/repo python e1z_read.py E1Y_DIR E1Z_DIR [LARGE=0.15]

The base line is v12: the search's pick unless the engine adviser as shipped (16 particles, 5000 nodes,
aversion 3, margin 0.03) overrules it.  Against it, three ways of using the network's value for a move
(the judge is e1y.py's: Stockfish depth 10 on the true board; "large" = a move losing LARGE of win probability):

  mix     the shipped hook: the adviser's values and the network's blended, the network weighing
          truth_weight + truth_thin * (1 - coverage), then the adviser's own margin rule
  net     the network alone among the search's candidates, same margin rule
  netall  the network's best move of ALL legal moves replaces v12's move when the network puts it a margin above

Settings of a family are chosen on one half of the games (by the hash of the id) and counted on the other half,
both ways round, so no number below was picked on the decisions it is counted on.  The marks of the phase
(README, set before the run) are read off the pooled ahead-2+ and level decisions.  One-off analysis script.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from sprint.bot.engine_adviser import weighted_values
from sprint.bot.search_bot import blend, overrule
from sprint.data.build_dataset import game_index_for

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "enginebelief-2026-12-03"))
from e1y_read import BANDS, RESAMPLES, interval, load, loss  # noqa: E402

SHIPPED = ("c", 16, 3.0, 0.03)     # call, particles, aversion, margin of v12's adviser
MARGINS = (0.02, 0.03, 0.05, 0.08)
WEIGHTS = (0.1, 0.25, 0.5, 0.75)
THINS = (0.0, 0.5, 1.0)
PASS, KILL = 0.25, 0.15            # net share of v12's large errors removed: a match from PASS, closed under KILL


def net_value(net: dict[str, float], uci: str) -> float | None:
    return net.get(uci, net.get(uci[:4] + "q"))   # an under-promotion shares the queen's entry


def v12_move(row: dict) -> str:
    call, particles, aversion, margin = SHIPPED
    asked = row["calls"].get(call)
    if asked is None:
        return row["pick"]
    values = weighted_values([(w, v) for w, v in asked["rows"][:particles]], aversion)
    return overrule(row["pick"], asked["cands"], values, margin)[0]


def choose(row: dict, family: str, setting: tuple) -> str:
    """The move the bot would send with the network used this way."""
    call, particles, aversion, _ = SHIPPED
    asked, net = row["calls"].get(call), row["net"]
    if family == "netall":
        (margin,) = setting
        base = row["v12"]
        best = max(net, key=net.get)
        standing = net_value(net, base)
        return best if standing is not None and best != base and net[best] - standing >= margin else base
    if asked is None:
        return row["pick"]
    cands = asked["cands"]
    second = {move: net_value(net, move) for move in cands}
    if any(value is None for value in second.values()):
        return row["v12"]
    if family == "net":
        (margin,) = setting
        return overrule(row["pick"], cands, second, margin)[0]
    weight, thin, margin = setting
    values = weighted_values([(w, v) for w, v in asked["rows"][:particles]], aversion)
    return overrule(row["pick"], cands, blend(values, second, min(1.0, weight + thin * (1.0 - asked["cov"]))), margin)[0]


def compare(rows: list[dict], moves: list[str], large: float, rng: np.random.Generator) -> dict | None:
    """``moves`` against v12's on the same decisions: mean loss, its difference with an interval, large errors."""
    pairs = [(loss(r, m), loss(r, r["v12"]), r) for r, m in zip(rows, moves)]
    pairs = [(a, b, r) for a, b, r in pairs if a is not None and b is not None]
    if not pairs:
        return None
    by_game = defaultdict(list)
    for a, b, r in pairs:
        by_game[r["id"]].append(a - b)
    low, high = interval(by_game, rng)
    n = len(pairs)
    return {"n": n, "mean": sum(a for a, _, _ in pairs) / n, "base": sum(b for _, b, _ in pairs) / n, "low": low, "high": high,
            "fixed": sum(b >= large > a for a, b, _ in pairs), "new": sum(a >= large > b for a, b, _ in pairs),
            "was": sum(b >= large for _, b, _ in pairs), "changed": sum(m != r["v12"] for r, m in zip(rows, moves)) / len(rows)}


def text(result: dict | None) -> str:
    if result is None:
        return "nothing judged"
    net = result["fixed"] - result["new"]
    return (f"changes {result['changed']:5.1%} | loss {100 * result['mean']:.2f}% vs v12 {100 * result['base']:.2f}%: {100 * (result['mean'] - result['base']):+.2f}%"
            f" ({100 * result['low']:+.2f}..{100 * result['high']:+.2f}) | large: v12 {result['was']}, fixed {result['fixed']}, new {result['new']},"
            f" net {net:+d} = {net / max(result['was'], 1):+.0%}")


def main() -> None:
    e1y, e1z = Path(sys.argv[1]), Path(sys.argv[2])
    large = float(sys.argv[3]) if len(sys.argv) > 3 else 0.15
    rng = np.random.default_rng(5)
    nets = {(row["id"], row["ply"]): row for row in load(e1z)}
    rows = []
    for row in load(e1y):
        mine = nets.get((row["id"], row["ply"]))
        if mine is None:
            continue
        row = {**row, "net": mine["net"], "judged": {**row["judged"], **mine["extra"]}}
        row["v12"] = v12_move(row)
        row["half"] = game_index_for(row["id"]) % 2
        rows.append(row)
    print(f"{len(rows)} decisions of {len({r['id'] for r in rows})} games with the network's values; large = {large:.2f}; {RESAMPLES} resamples of whole games")
    main_bands = [r for r in rows if r["mat"] >= -1]     # ahead 2+ and level: where the marks are read
    families = {"mix": [(w, t, m) for w in WEIGHTS for t in THINS for m in MARGINS], "net": [(m,) for m in MARGINS],
                "netall": [(m,) for m in MARGINS]}

    def mean_loss(sub: list[dict], family: str, setting: tuple) -> float:
        values = [loss(r, choose(r, family, setting)) for r in sub]
        values = [v for v in values if v is not None]
        return sum(values) / max(len(values), 1)

    verdicts = {}
    for family, settings in families.items():
        picked = {half: min(settings, key=lambda s: mean_loss([r for r in main_bands if r["half"] == half], family, s)) for half in (0, 1)}
        moves = {id(r): choose(r, family, picked[1 - r["half"]]) for r in rows}   # the other half's setting
        print(f"\n=== {family}: chosen on half 0 {picked[0]}, on half 1 {picked[1]}; each counted on the other half")
        pooled = compare(main_bands, [moves[id(r)] for r in main_bands], large, rng)
        print(f"  ahead 2+ and level: {text(pooled)}")
        for band, test in BANDS:
            sub = [r for r in rows if test(r)]
            print(f"  {band:10s}: {text(compare(sub, [moves[id(r)] for r in sub], large, rng))}")
        for label, test in (("truth under 1% of the belief", lambda r: r["truth"] < 0.01), ("truth 1% or more", lambda r: r["truth"] >= 0.01)):
            sub = [r for r in main_bands if test(r)]
            print(f"  {label}: {text(compare(sub, [moves[id(r)] for r in sub], large, rng))}")
        verdicts[family] = pooled
        print("  every setting on ALL decisions of the two bands (not out of sample; for the shape only):")
        for setting in settings:
            result = compare(main_bands, [choose(r, family, setting) for r in main_bands], large, rng)
            print(f"    {str(setting):22s} {text(result)}")
    print(f"\n=== the marks (pooled ahead 2+ and level, out of sample): a match from net {PASS:.0%} of v12's large errors with new at most"
          f" half of fixed and the loss interval below zero; closed under {KILL:.0%} or with zero inside the interval")
    for family, pooled in verdicts.items():
        if pooled is None:
            continue
        share = (pooled["fixed"] - pooled["new"]) / max(pooled["was"], 1)
        clear = pooled["high"] < 0.0
        if share >= PASS and clear and pooled["new"] <= pooled["fixed"] / 2:
            word = "PASS"
        elif share < KILL or not clear:
            word = "closed"
        else:
            word = "between the marks"
        print(f"  {family:7s} net {share:+.0%}, interval {100 * pooled['low']:+.2f}..{100 * pooled['high']:+.2f}: {word}")


if __name__ == "__main__":
    main()
