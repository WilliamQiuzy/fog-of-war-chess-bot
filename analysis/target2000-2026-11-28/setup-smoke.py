#!/usr/bin/env python3
"""Smoke test of --repertoire with the live bot's settings: Black's first moves against scripted White openings.

    setup-smoke.py [BUDGET_SCALE]      (run from the repository root with the .venv python)

Prints, per White opening, Black's moves with the setup field of its log (the set-up's move, or "-" when
the search kept its own).  A handful of short searches; not a strength test.
"""
from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import chess

from sprint.bot.hybrid_bot import HybridPlayer, load_net
from sprint.bot.search_bot import load_eval_weights, load_opponent_net
try:
    from sprint.search.testkit import referee
except ImportError:  # an unpacked submission has no test kit: the same names come from the starter rules
    import sprint.starter_rules as referee

RUNS = Path.home() / "fow-sprint" / "runs"
OPTIONS = {"aversion": 3.0, "belief_particles": 40000.0, "deepen_fraction": 0.15, "late_reduction": 1.0,
           "loss_tolerance": 0.0, "null_reduction": 2.0, "partial_second": 1.0, "prior_bonus": 0.15,
           "prior_check_weight": 0.4, "prior_eval_strength": 0.75, "prior_floor": 0.05, "prior_threads": 4.0,
           "risk_rule": 2.0, "risk_strength": 1.0, "time_base": 1.2, "time_cap": 12.0, "time_share": 0.05,
           "tt_megabytes": 64.0, "unaware": 0.3}
SETUP = ("c7c6", "d7d5", "c8f5", "e7e6", "b8d7", "g8f6", "c6d5", "e6d5", "d5e4")
WHITE_LINES = {
    "queen's gambit": "d2d4 c2c4 b1c3 g1f3 c1f4 e2e3 f1d3 e1g1",
    "exchange slav": "d2d4 c2c4 c4d5 b1c3 c1f4 e2e3 f1d3 g1f3",
    "london": "d2d4 c1f4 e2e3 g1f3 f1d3 b1d2 c2c3 e1g1",
    "caro, exchange": "e2e4 d2d4 e4d5 f1d3 c2c3 c1f4 g1f3 e1g1",
    "caro, knights": "e2e4 d2d4 b1c3 c3e4 g1f3 f1d3 e1g1 c1f4",
    "caro, advance": "e2e4 d2d4 e4e5 g1f3 f1e2 e1g1 c2c3 b1d2",
    "early queen": "d2d4 c2c3 d1a4 c1f4 e2e3 g1f3 b1d2 f1d3",
}


def main() -> int:
    scale = float(sys.argv[1]) if len(sys.argv) > 1 else 0.15
    model = load_net(RUNS / "box-v3-risk-128x10" / "ckpt-best.pt")
    weights = load_eval_weights(RUNS / "eval-v4" / "eval.json", "smoke")
    opponent = load_opponent_net(RUNS / "opp-a" / "opp.bin", "smoke")
    for name, line in WHITE_LINES.items():
        log = io.StringIO()
        player = HybridPlayer(chess.BLACK, model, seed=7, budget_scale=scale, options=dict(OPTIONS), log=log,
                              guidance={"weight_strength": 0.0}, variety=6, eval_weights=weights,
                              opponent_net=opponent, repertoire="slav")
        board = referee.FowBoard()
        player.observe(referee.observation(board, chess.BLACK))
        gaps = []
        for wanted in line.split():
            move = chess.Move.from_uci(wanted)
            if move not in referee.fow_moves(board):  # the script no longer fits: any quiet move
                move = next(m for m in referee.fow_moves(board) if not board.is_capture(m))
            board.push(move)
            player.observe(referee.observation(board, chess.BLACK))
            if board.king(chess.BLACK) is None:
                break
            reply = player.choose(120.0)
            table = {entry["m"]: entry for entry in player.engine.last_decision()["top"]}
            best = max(player._score(entry) for entry in table.values())
            gaps.append({uci: round(best - player._score(table[uci]), 2) for uci in SETUP if uci in table}
                        | {"sent": round(best - player._score(table[reply.uci()]), 2)})
            player.record(reply)
            board.push(reply)
            player.observe(referee.observation(board, chess.BLACK))
        rows = [json.loads(text) for text in log.getvalue().splitlines() if text.startswith("{")]
        problems = [text for text in log.getvalue().splitlines() if not text.startswith("{")]
        print(f"{name:16s} White {line}")
        print(f"{'':16s} Black " + " ".join(f"{row['sent']}{'' if row.get('setup', '-') != '-' else '*'}" for row in rows)
              + f"   (* = the search's own move; depth {[row.get('depth') for row in rows]})")
        for number, gap in enumerate(gaps, 1):
            print(f"{'':16s} move {number}: below the search's best -> {gap}")
        for text in problems:
            print("   ", text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
