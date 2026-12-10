"""What the candidate would play in a strong ladder team's seat, under different settings.

Archived games in which a team rated SEAT or more faced a team rated FACING or more are replayed from
the strong team's side.  In every position each setting's bot chooses on its own belief; the choice is
compared with the move the strong team played and judged on the true position (does the reply take
the king, can it win a piece by captures).
    PYTHONPATH=. python dose-ladder.py GAMES SEAT FACING SCALE NAME=VALUE[,NAME=VALUE] ...
"""
import io, json, os, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import torch

ROOT = Path(os.environ.get("FOW_ROOT", Path.home() / "fow"))  # the box layout; ~/fow-sprint on the Mac
BASE = {"risk_rule": 2, "loss_tolerance": 0, "risk_strength": 1, "prior_bonus": 0.15}

def one_game(job):
    moves, white, scale, settings = job
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard, observation
    torch.set_num_threads(1)
    model = load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt")
    weights = pywrap.read_eval_weights(ROOT / "runs/eval-v1/eval.json")
    players = [HybridPlayer(white, model, seed=1, threads=1, budget_scale=scale, log=io.StringIO(),
                            options={**BASE, **{k: v for k, v in extra.items() if not k.startswith("guide.")}},
                            guidance={k[6:]: v for k, v in extra.items() if k.startswith("guide.")},
                            eval_weights=weights) for extra in settings]
    truth = FowBoard()
    rows = []
    for t in range(len(moves) + 1):
        view = observation(truth, white)
        for player in players:
            player.observe(view)
        if t == len(moves):
            break
        played = chess.Move.from_uci(moves[t])
        if (t % 2 == 0) == white:
            row = []
            for player in players:
                move = player.choose(100.0)
                after = truth.copy()
                after.push(move)
                king = after.king(white)
                lost = king is None or after.is_attacked_by(not white, king)
                row.append((move == played, bool(lost), 0 if lost else pywrap.capture_gain(after.fen())))
                player.record(played)
            rows.append(row)
        truth.push(played)
    return rows

def pick(games, seat, facing):
    from sprint.data.replay_store import _shard_paths, iter_shard_records
    board = json.loads((ROOT / "data/leaderboard-20261119T2223Z.json").read_text())
    rating = {p["id"]: p["rating"] for p in board["players"] if p.get("rating") is not None}
    jobs = []
    for shard in reversed(_shard_paths(ROOT / "data/replays", "compact")):
        for record in iter_shard_records(shard):
            if len(record["moves"]) < 24:
                continue
            white, black = rating.get(record.get("whitePlayerId"), 0), rating.get(record.get("blackPlayerId"), 0)
            if white >= seat and black >= facing:
                jobs.append((record["moves"], True))
            elif black >= seat and white >= facing:
                jobs.append((record["moves"], False))
            if len(jobs) >= games:
                return jobs
    return jobs

if __name__ == "__main__":
    games, seat, facing, scale = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
    labels = sys.argv[5:]
    settings = [dict((item.split("=")[0], float(item.split("=")[1])) for item in label.split(",") if "=" in item) for label in labels]
    if os.environ.get("SAMPLE"):  # a prepared, balanced sample (belief-teams.py): [moves, seat is White, team faced]
        chosen = json.loads(Path(os.environ["SAMPLE"]).read_text())
        step = max(1, len(chosen) // games)
        picked = [(moves, white) for moves, white, _ in chosen[::step]][:games]
    else:
        picked = pick(games, seat, facing)
    jobs = [(moves, white, scale, settings) for moves, white in picked]
    with ProcessPoolExecutor(max_workers=int(os.environ.get("WORKERS", 10))) as pool:
        rows = [row for game in pool.map(one_game, jobs) for row in game]
    n = len(rows)
    print(f"{n} positions from {len(jobs)} games in the seat of teams rated {seat:.0f}+ facing {facing:.0f}+, budget scale {scale}")
    for i, label in enumerate(labels):
        agree = sum(row[i][0] for row in rows) / n
        king = sum(row[i][1] for row in rows) / n
        piece = sum(row[i][2] >= 300 for row in rows) / n
        queen = sum(row[i][2] >= 800 for row in rows) / n
        mean = sum(row[i][2] for row in rows) / n
        saved = sum(row[0][1] and not row[i][1] for row in rows); cost = sum(row[i][1] and not row[0][1] for row in rows)
        print(f"  {label:58s} plays the team's move {agree:6.1%} | king lost {1000 * king:5.1f}/1000 | reply wins a piece {1000 * piece:6.1f}/1000 | a queen's worth {1000 * queen:5.1f}/1000 | mean at risk {mean:5.1f} cp | kings kept that the first setting lost {saved}, lost that it kept {cost}")
