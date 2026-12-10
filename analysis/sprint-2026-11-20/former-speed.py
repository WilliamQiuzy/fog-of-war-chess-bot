"""Belief update time with the larger opponent model on the heaviest particles (a random model of a given shape is
enough for timing), on a few archived games from White's seat.
    PYTHONPATH=. python former-speed.py OPP.bin WIDTH LAYERS [games]
"""
import json, sys, time
from pathlib import Path
import chess, torch
from sprint.search import pywrap
from sprint.search.pywrap import SearchEngine
from sprint.starter_rules import FowBoard, observation
from sprint.train.train_opp import PieceModel
HOME = Path.home()
net = pywrap.read_opponent_net(sys.argv[1])
width, layers = int(sys.argv[2]), int(sys.argv[3])
games = int(sys.argv[4]) if len(sys.argv) > 4 else 4
torch.manual_seed(0)
model = PieceModel(width, layers, heads=4, key=64, expand=2)
former = (model.shape(), model.flat())
weights = pywrap.read_eval_weights(HOME / "fow/runs/eval-v4/eval.json")
sample = json.loads((HOME / "fow/runs/logs/seat-material-1.sample.json").read_text())
picked = [moves for moves, white, team in sample if white and len(moves) > 60][:games]
for label, close, threads in (("network only, 4 threads", 0, 4), ("+ former on 512, 4 threads", 512, 4), ("+ former on 1024, 4 threads", 1024, 4),
                              ("+ former on 2048, 4 threads", 2048, 4), ("+ former on 1024, 1 thread", 1024, 1)):
    rows = []
    for moves in picked:
        engine = SearchEngine(chess.WHITE, seed=1, max_particles=40000, threads=2)
        engine.set_eval_weights(weights)
        for name, value in (("prior_floor", 0.05), ("prior_threads", threads), ("prior_close", close)):
            engine.set_option(name, value)
        engine.set_opponent_net(net)
        engine.set_opponent_former(former)
        board = FowBoard()
        for t, uci in enumerate(moves):
            started = time.perf_counter()
            engine.observe(observation(board, chess.WHITE))
            spent = time.perf_counter() - started
            if t % 2 == 0:
                rows.append((engine.particle_count(), spent))
                engine.record_move(uci)
            board.push(chess.Move.from_uci(uci))
    q = lambda xs, f: 1000 * sorted(xs)[int(f * (len(xs) - 1))] if xs else float("nan")
    parts = []
    for low, high in ((0, 200), (200, 2000), (2000, 39999), (39999, 10 ** 9)):
        g = [s for n, s in rows if low <= n < high]
        parts.append(f"{low}-{min(high, 99999)}: median {q(g, .5):5.0f} ms, 90% {q(g, .9):5.0f}, max {q(g, 1):5.0f}")
    print(f"{label:30s} | " + " | ".join(parts))
