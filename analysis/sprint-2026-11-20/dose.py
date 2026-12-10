"""What the candidate would have played in saved games under different settings, and what that move risked.

For every position in which our side (A) moved, each setting's bot chooses on the same belief; the
moves are judged on the true position: can the reply take the king, can it win a minor piece or more
by captures.   PYTHONPATH=. python dose.py GAMES SCALE MATCH NAME=VALUE[,NAME=VALUE] ...
"""
import io, json, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import torch

BASE = {"risk_rule": 2, "loss_tolerance": 0, "risk_strength": 1, "prior_bonus": 0.15}

def one_game(job):
    path, scale, settings = job
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard
    torch.set_num_threads(1)
    home = Path.home()
    model = load_net(home / "fow/runs/box-v3-risk-128x10/ckpt-best.pt")
    weights = pywrap.read_eval_weights(home / "fow/runs/eval-v1/eval.json")
    game = json.loads(Path(path).read_text())
    white = game["white"] == "A"
    side = "white" if white else "black"
    players = [HybridPlayer(white, model, seed=1, threads=1, budget_scale=scale, log=io.StringIO(),
                            options={**BASE, **extra}, eval_weights=weights) for extra in settings]
    truth = FowBoard()
    frames = game["frames"]
    rows = []
    for t, frame in enumerate(frames):
        for player in players:
            player.observe(frame[side])
        if t == len(frames) - 1:
            break
        played = chess.Move.from_uci(frames[t + 1]["move"])
        if (t % 2 == 0) == white:
            clock = frame["clocks"][0 if white else 1]
            row = []
            for player in players:
                move = player.choose(clock)
                after = truth.copy()
                after.push(move)
                king = after.king(white)
                lost = king is None or after.is_attacked_by(not white, king)
                row.append((move.uci(), bool(lost), 0 if lost else pywrap.capture_gain(after.fen())))
                player.record(played)
            rows.append(row)
        truth.push(played)
    return rows

if __name__ == "__main__":
    games, scale, match = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
    labels = sys.argv[4:]
    settings = [dict((item.split("=")[0], float(item.split("=")[1])) for item in label.split(",") if "=" in item) for label in labels]
    paths = [str(p) for p in sorted((Path.home() / "fow/runs/arena" / match).glob("pair*-a?.json"))[:games]]
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows = [row for game in pool.map(one_game, [(p, scale, settings) for p in paths]) for row in game]
    n = len(rows)
    print(f"{match}: {n} positions from {len(paths)} games, budget scale {scale}")
    for i, label in enumerate(labels):
        same = sum(row[i][0] == row[0][0] for row in rows) / n
        king = sum(row[i][1] for row in rows) / n
        piece = sum(row[i][2] >= 300 for row in rows) / n
        queen = sum(row[i][2] >= 800 for row in rows) / n
        mean = sum(row[i][2] for row in rows) / n
        print(f"  {label:44s} same move as first setting {same:6.1%} | king lost {1000 * king:5.1f}/1000 | reply wins a piece {1000 * piece:6.1f}/1000 | a queen's worth {1000 * queen:5.1f}/1000 | mean material at risk {mean:5.1f} cp")
