#!/usr/bin/env python3
"""Why does a candidate search shallower than the partner?  A few moves of one sparring game with both bots' log lines.

    PYTHONPATH=~/fow-sprint/repo python diag-time.py "A OPTIONS" [PLIES=24]

Plays A (White) against v10 as spar.py does (no truth for the partner) and prints, per move, the
budget, the milliseconds spent, depth, particles searched, nodes, and the solve's statistics.
One-off analysis script.
"""
import io, json, sys
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
V9 = {"aversion": 3, "belief_particles": 40000, "deepen_fraction": 0.15, "late_reduction": 1, "loss_tolerance": 0,
      "null_reduction": 2, "partial_second": 1, "prior_bonus": 0.15, "prior_check_weight": 0.4, "prior_eval_strength": 0.75,
      "prior_floor": 0.05, "prior_threads": 2, "risk_rule": 2, "risk_strength": 1, "time_base": 1.2, "time_cap": 12,
      "time_share": 0.05, "tt_megabytes": 64, "unaware": 0.3}


def main() -> None:
    import torch
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, fow_moves, observation
    torch.set_num_threads(1)
    text = sys.argv[1]
    plies = int(sys.argv[2]) if len(sys.argv) > 2 else 24
    given = {} if text in ("", "-") else {item.split("=")[0]: float(item.split("=")[1]) for item in text.split(",")}
    net = load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt")
    weights = pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json")
    opponent = pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin"))
    players = {}
    for white, options in ((True, {**V9, **given}), (False, dict(V9))):
        players[white] = HybridPlayer(white, net, seed=7 + white, threads=2, budget_scale=0.2, options=options, log=io.StringIO(), variety=6,
                                      eval_weights=weights, book=7, opponent_net=opponent, guidance={"weight_strength": 0.0})
    truth = FowBoard()
    for _ in range(plies):
        for side in (True, False):
            players[side].observe(observation(truth, side))
        mover = players[truth.turn]
        move = mover.choose(100.0)
        if move not in fow_moves(truth):
            break
        mover.record(move)
        truth.push(move)
    for white, name in ((True, "A"), (False, "B")):
        print(name)
        for line in players[white].log.getvalue().splitlines():
            if line.startswith("{"):
                row = json.loads(line)
                print("  ", {key: row.get(key) for key in ("n", "sent", "budget", "ms", "belief_ms", "depth", "particles", "used", "nodes", "solve")})
            else:
                print("  ", line[:200])


if __name__ == "__main__":
    main()
