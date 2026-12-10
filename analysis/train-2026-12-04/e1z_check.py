#!/usr/bin/env python3
"""How well does each opinion know the judged value of the search's candidates?  A look under e1z_read.py.

    PYTHONPATH=~/fow-sprint/repo python e1z_check.py E1Y_DIR E1Z_DIR

For every decision of the test set where the adviser was asked: the engine adviser's value of each candidate
(as shipped: 16 particles, aversion 3) and the truth head's, each against the judge's value after the move
(Stockfish depth 10 on the true board).  Printed per slice: the mean absolute error of the two opinions, the
mean rank correlation of each with the judge inside a decision, how the two errors go together, and the loss
of a few ways of choosing among the candidates (the search's pick, each opinion's own best, the judge's best,
the mean candidate).  It chooses nothing and no mark is read off it; it says whether the head is wrong or
only blunt.  One-off analysis script.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from sprint.bot.engine_adviser import weighted_values

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "enginebelief-2026-12-03"))
from e1y_read import load, loss  # noqa: E402
from e1z_read import SHIPPED, net_value, v12_move  # noqa: E402


def ranks(values: list[float]) -> np.ndarray:
    order = np.argsort(values)
    out = np.empty(len(values))
    out[order] = np.arange(len(values))
    return out


def rank_agreement(a: list[float], b: list[float]) -> float | None:
    if len(a) < 3 or len(set(a)) < 2 or len(set(b)) < 2:
        return None
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def main() -> None:
    e1y, e1z = Path(sys.argv[1]), Path(sys.argv[2])
    call, particles, aversion, _ = SHIPPED
    nets = {(row["id"], row["ply"]): row for row in load(e1z)}
    kept = []
    for row in load(e1y):
        mine, asked = nets.get((row["id"], row["ply"])), row["calls"].get(call)
        if mine is None or asked is None or row["mat"] < -1:
            continue
        adviser = weighted_values([(w, v) for w, v in asked["rows"][:particles]], aversion)
        moves = [m for m in asked["cands"] if m in adviser and net_value(mine["net"], m) is not None
                 and row["judged"].get(m) is not None and row["judged"][m][0] is not None]
        if len(moves) < 2:
            continue
        kept.append({"row": row, "moves": moves, "judge": [row["judged"][m][0] for m in moves], "adviser": [adviser[m] for m in moves],
                     "net": [net_value(mine["net"], m) for m in moves], "cov": asked["cov"], "v12": v12_move(row)})
    print(f"{len(kept)} decisions (ahead 2+ and level) with two or more candidates that all three have a value for")
    slices = (("all", lambda k: True), ("truth under 1% of the belief", lambda k: k["row"]["truth"] < 0.01),
              ("truth 1% or more", lambda k: k["row"]["truth"] >= 0.01), ("coverage under 0.5", lambda k: k["cov"] < 0.5))
    for name, test in slices:
        sub = [k for k in kept if test(k)]
        if not sub:
            continue
        err = {who: np.concatenate([np.abs(np.subtract(k[who], k["judge"])) for k in sub]) for who in ("adviser", "net")}
        signed = {who: np.concatenate([np.subtract(k[who], k["judge"]) for k in sub]) for who in ("adviser", "net")}
        agree = {who: [x for x in (rank_agreement(k[who], k["judge"]) for k in sub) if x is not None] for who in ("adviser", "net")}
        both = float(np.corrcoef(signed["adviser"], signed["net"])[0, 1])
        print(f"\n=== {name}: {len(sub)} decisions, {len(err['net'])} candidate moves")
        for who in ("adviser", "net"):
            print(f"  {who:7s} mean |value - judge| {err[who].mean():.3f} (bias {signed[who].mean():+.3f}), rank agreement with the judge inside a decision"
                  f" {np.mean(agree[who]):+.3f} ({len(agree[who])} decisions)")
        print(f"  the two errors go together: correlation {both:+.2f}")
        mean = 0.5 * (np.concatenate([k["adviser"] for k in sub]) + np.concatenate([k["net"] for k in sub]))
        print(f"  the plain mean of the two: mean |value - judge| {np.abs(mean - np.concatenate([k['judge'] for k in sub])).mean():.3f}")

        def lost(choose) -> float:
            values = [loss(k["row"], choose(k)) for k in sub]
            values = [v for v in values if v is not None]
            return 100.0 * sum(values) / max(len(values), 1)

        best_of = lambda who: (lambda k: k["moves"][int(np.argmax(k[who]))])  # noqa: E731
        print(f"  loss of a choice among these candidates: the search's pick {lost(lambda k: k['row']['pick']):.2f}%, v12 {lost(lambda k: k['v12']):.2f}%,"
              f" the adviser's best {lost(best_of('adviser')):.2f}%, the net's best {lost(best_of('net')):.2f}%,"
              f" the judge's best {lost(best_of('judge')):.2f}%,"
              f" the mean candidate {100.0 * float(np.mean([k['row']['before'] - np.mean(k['judge']) for k in sub])):.2f}%")


if __name__ == "__main__":
    main()
