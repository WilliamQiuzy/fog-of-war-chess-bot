#!/usr/bin/env python3
"""Where is the truth head wrong -- in what it cannot see, or in what it cannot calculate?  After the verdict.

    PYTHONPATH=~/fow-sprint/repo python e1z_where.py E1Y_DIR E1Z_DIR

The same decisions and values as e1z_check.py (ahead 2+ and level; the adviser as shipped, the head, the judge),
cut four ways: by the weight our belief gives the true position, by the size of the belief (one particle = we
know the board), by how sharp the decision is (the spread of the judge's values over the candidates) and by
the ply.  Per cut: the two opinions' mean error against the judge and the loss of choosing by each.
Chooses nothing; one-off analysis script.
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


def table(title: str, kept: list[dict], key, edges: list[tuple[str, float, float]]) -> None:
    print(f"\n=== {title}")
    print(f"  {'':22s} {'n':>6s} | error: adviser   head | loss: search    v12  adviser's best  head's best  judge's best")
    for name, low, high in edges:
        sub = [k for k in kept if low <= key(k) < high]
        if len(sub) < 30:
            continue
        err = {who: float(np.concatenate([np.abs(np.subtract(k[who], k["judge"])) for k in sub]).mean()) for who in ("adviser", "net")}

        def lost(choose) -> float:
            values = [v for v in (loss(k["row"], choose(k)) for k in sub) if v is not None]
            return 100.0 * sum(values) / max(len(values), 1)

        best = lambda who: (lambda k: k["moves"][int(np.argmax(k[who]))])  # noqa: E731
        print(f"  {name:22s} {len(sub):6d} |        {err['adviser']:.3f}    {err['net']:.3f} |       {lost(lambda k: k['row']['pick']):5.2f}%  {lost(lambda k: k['v12']):5.2f}%"
              f"         {lost(best('adviser')):5.2f}%       {lost(best('net')):5.2f}%        {lost(best('judge')):5.2f}%")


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
        judge = [row["judged"][m][0] for m in moves]
        kept.append({"row": row, "moves": moves, "judge": judge, "adviser": [adviser[m] for m in moves],
                     "net": [net_value(mine["net"], m) for m in moves], "v12": v12_move(row), "spread": max(judge) - min(judge)})
    print(f"{len(kept)} decisions (ahead 2+ and level)")
    inf = float("inf")
    table("by the weight our belief gives the true position", kept, lambda k: k["row"]["truth"],
          [("none at all", -1.0, 1e-12), ("under 0.1%", 1e-12, 0.001), ("0.1% to 1%", 0.001, 0.01), ("1% to 10%", 0.01, 0.1),
           ("10% to 50%", 0.1, 0.5), ("50% or more", 0.5, inf)])
    table("by the size of our belief (particles)", kept, lambda k: k["row"]["particles"],
          [("1 (board known)", 1, 2), ("2 to 10", 2, 11), ("11 to 100", 11, 101), ("101 to 1000", 101, 1001), ("over 1000", 1001, inf)])
    table("by how sharp the decision is (spread of the judge's values over the candidates)", kept, lambda k: k["spread"],
          [("under 0.03", 0.0, 0.03), ("0.03 to 0.10", 0.03, 0.10), ("0.10 to 0.30", 0.10, 0.30), ("0.30 or more", 0.30, inf)])
    table("by ply", kept, lambda k: k["row"]["ply"], [("under 20", 0, 20), ("20 to 39", 20, 40), ("40 to 69", 40, 70), ("70 or more", 70, inf)])
    known = [k for k in kept if k["row"]["truth"] >= 0.5]
    if known:
        sharp = [k for k in known if k["spread"] >= 0.10]
        print(f"\nwhere the belief gives the truth 50% or more AND the decision is sharp (spread 0.10+): {len(sharp)} decisions")
        if sharp:
            for who in ("adviser", "net"):
                hit = np.mean([k["moves"][int(np.argmax(k[who]))] == k["moves"][int(np.argmax(k["judge"]))] for k in sharp])
                err = float(np.concatenate([np.abs(np.subtract(k[who], k["judge"])) for k in sharp]).mean())
                print(f"  {who:7s} error {err:.3f}, picks the judge's best in {hit:.0%}")


if __name__ == "__main__":
    main()
