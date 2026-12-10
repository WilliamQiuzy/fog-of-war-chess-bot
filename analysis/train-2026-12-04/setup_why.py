"""Why the set-up's move was not played: the search's table at each of Black's first moves in one scripted line.  Scratch.

    PYTHONPATH=~/fow-sprint/repo python setup_why.py REPERTOIRE SCALE SEED WHITE_MOVE...
"""
import io
import sys
from pathlib import Path

import chess

from sprint.bot.hybrid_bot import HybridPlayer, load_net
from sprint.bot.search_bot import load_eval_weights, load_opponent_net
from sprint.search.testkit import referee

sys.path.insert(0, str(Path.home() / "fow-sprint/runs/analysis/train-2026-12-04"))
from setup_smoke import OPTIONS, RUNS  # noqa: E402

repertoire, scale, seed = sys.argv[1], float(sys.argv[2]), int(sys.argv[3])
model = load_net(RUNS / "box-v3-risk-128x10" / "ckpt-best.pt")
weights = load_eval_weights(RUNS / "eval-v4" / "eval.json", "smoke")
opponent = load_opponent_net(RUNS / "opp-a" / "opp.bin", "smoke")
player = HybridPlayer(chess.BLACK, model, seed=seed, budget_scale=scale, options=dict(OPTIONS), log=io.StringIO(),
                      guidance={"weight_strength": 0.0}, variety=6, eval_weights=weights, opponent_net=opponent, repertoire=repertoire)
board = referee.FowBoard()
player.observe(referee.observation(board, chess.BLACK))
for wanted in sys.argv[4:]:
    board.push(chess.Move.from_uci(wanted))
    player.observe(referee.observation(board, chess.BLACK))
    reply = player.choose(120.0)
    top = player.engine.last_decision()["top"]
    best = max(player._score(entry) for entry in top)
    shown = sorted(top, key=lambda entry: -player._score(entry))[:4] + [entry for entry in top if entry["m"] in ("e7e6", "c8f5", "b8d7", "g8f6", "e6f5", "c6d5", "d8d5")]
    print(f"after {wanted}: sent {reply.uci()} (set-up: {player.setup_move}) | " + " | ".join(
        f"{entry['m']} below best {best - player._score(entry):.2f} l={entry['l']:.3f} f={entry.get('f', 1)}" for entry in shown))
    player.record(reply)
    board.push(reply)
    player.observe(referee.observation(board, chess.BLACK))
