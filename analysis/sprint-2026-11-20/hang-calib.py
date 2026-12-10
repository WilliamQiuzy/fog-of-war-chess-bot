"""How well the belief predicts that the reply to our move wins material.

Replays saved games of a match through the candidate's belief (our side is A) and, for every move
A played, compares the belief's chance that the reply can win at least a minor piece by captures
with what was true.  Run from the repo: PYTHONPATH=. python hang-calib.py MATCH GAMES OUT.json
"""
import os
WHO = os.environ.get("WHO", "A")  # the side whose belief is replayed
PATTERN = "pair*-a?.json" if WHO == "A" else "*.json"
import io, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import torch

TOP = 300  # heaviest particles looked at
BIG = 300  # centipawns: a minor piece

def one_game(path: str) -> list[dict]:
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.search.testkit import key_to_fen
    from sprint.starter_rules import FowBoard
    torch.set_num_threads(1)
    model = load_net(Path.home() / "fow/runs/box-v3-risk-128x10/ckpt-best.pt")
    game = json.loads(Path(path).read_text())
    white = game["white"] == WHO
    side = "white" if white else "black"
    player = HybridPlayer(white, model, seed=1, threads=1, log=io.StringIO())
    truth = FowBoard()
    frames = game["frames"]
    rows = []
    for t, frame in enumerate(frames):
        player.observe(frame[side])
        if t == len(frames) - 1:
            break
        played = chess.Move.from_uci(frames[t + 1]["move"])
        if (t % 2 == 0) == white:
            clock = frame["clocks"][0 if white else 1]
            player._clock, player._outputs = clock, None
            player._update_belief(clock)
            if player.engine is None:
                break
            particles = sorted(player.engine.particles(), key=lambda item: -item[1])
            total = sum(weight for _, weight in particles)
            top = particles[:TOP]
            covered = sum(weight for _, weight in top)
            after = truth.copy()
            after.push(played)
            true_gain = pywrap.capture_gain(after.fen())
            mean = big = 0.0
            for key, weight in top:
                board = chess.Board(key_to_fen(key))
                board.push(played)
                gain = pywrap.capture_gain(board.fen())
                mean += weight * gain
                big += weight * (gain >= BIG)
            piece = truth.piece_at(played.from_square)
            rows.append({"game": Path(path).name, "n": t // 2, "piece": piece.symbol().lower() if piece else "?",
                         "capture": truth.piece_at(played.to_square) is not None, "particles": len(particles),
                         "covered": covered / total if total else 0.0, "p_big": big / covered if covered else 0.0,
                         "mean": mean / covered if covered else 0.0, "true": true_gain,
                         "truth_weight": player.engine.weight_of(truth.fen()) / total if total else 0.0})
            player.record(played)
        truth.push(played)
    return rows

if __name__ == "__main__":
    folder = Path.home() / "fow/runs/arena" / sys.argv[1]
    paths = [str(p) for p in sorted(folder.glob(PATTERN))][: int(sys.argv[2])]
    with ProcessPoolExecutor(max_workers=8) as pool:
        rows = [row for game in pool.map(one_game, paths, chunksize=2) for row in game]
    Path(sys.argv[3]).write_text(json.dumps(rows))
    print(len(rows), "moves from", len(paths), "games")
