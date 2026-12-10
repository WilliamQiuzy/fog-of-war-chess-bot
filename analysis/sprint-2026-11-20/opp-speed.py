"""Belief update time with the hand-written and the learned opponent model, on a few archived games from White's seat.
    PYTHONPATH=. python opp-speed.py OPP.bin [games]
"""
import json, sys, time
from pathlib import Path
import chess
from sprint.search import pywrap
from sprint.search.pywrap import SearchEngine
from sprint.starter_rules import FowBoard, observation
HOME = Path.home()
net = pywrap.read_opponent_net(sys.argv[1])
games = int(sys.argv[2]) if len(sys.argv) > 2 else 6
weights = pywrap.read_eval_weights(HOME / "fow/runs/eval-v4/eval.json")
sample = json.loads((HOME / "fow/runs/logs/seat-material-1.sample.json").read_text())
picked = [moves for moves, white, team in sample if white and len(moves) > 60][:games]
for label, use_net, threads in (("hand-written, 1 thread", False, 1), ("network, 1 thread", True, 1), ("hand-written, 4 threads", False, 4), ("network, 4 threads", True, 4)):
    rows = []
    for moves in picked:
        engine = SearchEngine(chess.WHITE, seed=1, max_particles=40000, threads=2)
        engine.set_eval_weights(weights)
        for name, value in (("prior_eval_strength", 0.75), ("prior_floor", 0.05), ("prior_check_weight", 0.4), ("prior_castle_weight", 12), ("prior_threads", threads)):
            engine.set_option(name, value)
        if use_net:
            engine.set_opponent_net(net)
        board = FowBoard()
        for t, uci in enumerate(moves):
            started = time.perf_counter()
            engine.observe(observation(board, chess.WHITE))
            spent = time.perf_counter() - started
            if t % 2 == 0:
                rows.append((engine.particle_count(), spent))
                engine.record_move(uci)
            board.push(chess.Move.from_uci(uci))
    big = sorted(s for n, s in rows if n >= 39999)
    mid = sorted(s for n, s in rows if 5000 <= n < 39999)
    q = lambda xs, f: 1000 * xs[int(f * (len(xs) - 1))] if xs else float("nan")
    print(f"{label:24s} {len(rows)} updates | at the cap ({len(big)}): median {q(big, .5):6.0f} ms, 90% {q(big, .9):6.0f}, max {q(big, 1):6.0f} | 5000-40000 ({len(mid)}): median {q(mid, .5):5.0f} ms, max {q(mid, 1):5.0f}")
