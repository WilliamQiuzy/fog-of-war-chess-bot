"""How good the belief is against strong ladder teams, for belief settings given on the command line.

Replays archived ladder games through the candidate's belief from the side of the player facing a team
rated MIN_RATING or more (observations are worked out from the true board), with the weights the search
would use, and scores the weight on the true position and the chance given to "the reply to the move
played wins a piece".
    PYTHONPATH=. python belief-ladder.py GAMES MIN_RATING LABEL [guide.NAME=VALUE | NAME=VALUE]...
"""
import io, json, math, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import torch

HOME = Path.home()
TOP = 300
BIG = 300

def one_game(job) -> list[tuple]:
    moves, white, guidance, options = job
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.search.testkit import key_to_fen
    from sprint.starter_rules import FowBoard, observation
    torch.set_num_threads(1)
    import os
    model = load_net(Path.home() / "fow/runs" / os.environ.get("NET", "box-v3-risk-128x10") / "ckpt-best.pt")
    weights = pywrap.read_eval_weights(HOME / "fow/runs/eval-v1/eval.json")
    options = dict(options)
    size = int(options.pop("max_particles", 20000))  # the belief's cap is the player's, not a library option
    player = HybridPlayer(white, model, seed=1, threads=1, log=io.StringIO(), guidance=guidance, options=options,
                          eval_weights=weights, max_particles=size)
    truth = FowBoard()
    rows = []
    for t in range(len(moves) + 1):
        player.observe(observation(truth, white))
        if t == len(moves):
            break
        played = chess.Move.from_uci(moves[t])
        if (t % 2 == 0) == white:
            player._clock, player._outputs = 120.0, None
            player._update_belief(120.0)
            if player.engine is None:
                break
            keys = [key for key, _ in player.engine.particles()]
            search = player.engine.search_weights()
            total = sum(search)
            order = sorted(range(len(keys)), key=lambda i: -search[i])
            truth_weight = 0.0
            if player.engine.weight_of(truth.fen()) > 0:
                placement, rest = truth.board_fen(), truth.fen().split()[1:4]
                for i in order:
                    fen = key_to_fen(keys[i]).split()
                    if fen[0] == placement and fen[1:4] == rest:
                        truth_weight = search[i] / total
                        break
                else:
                    for i in order:
                        if key_to_fen(keys[i]).split()[0] == placement:
                            truth_weight = search[i] / total
                            break
            after = truth.copy()
            after.push(played)
            king = after.king(white)
            if king is not None and not after.is_attacked_by(not white, king):
                true_big = pywrap.capture_gain(after.fen()) >= BIG
                big = covered = 0.0
                for i in order[:TOP]:
                    board = chess.Board(key_to_fen(keys[i]))
                    board.push(played)
                    big += search[i] * (pywrap.capture_gain(board.fen()) >= BIG)
                    covered += search[i]
                rows.append((len(keys), truth_weight, big / covered if covered else 0.0, true_big, player.engine.stats().get("recoveries", 0)))
            player.record(played)
        truth.push(played)
    return rows

def pick(games: int, floor: float):
    from sprint.data.replay_store import _shard_paths, iter_shard_records
    board = json.loads((HOME / "fow/data/leaderboard-20261119T2223Z.json").read_text())
    rating = {p["id"]: p["rating"] for p in board["players"] if p.get("rating") is not None}
    jobs = []
    for shard in reversed(_shard_paths(HOME / "fow/data/replays", "compact")):
        for record in iter_shard_records(shard):
            if len(record["moves"]) < 24:
                continue
            white, black = rating.get(record.get("whitePlayerId"), 0), rating.get(record.get("blackPlayerId"), 0)
            if black >= floor:
                jobs.append((record["moves"], True))   # we sit on White's side, facing the strong team
            elif white >= floor:
                jobs.append((record["moves"], False))
            if len(jobs) >= games:
                return jobs
    return jobs

if __name__ == "__main__":
    games, floor, label, settings = int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], sys.argv[4:]
    guidance = {item.split("=")[0][6:]: float(item.split("=")[1]) for item in settings if item.startswith("guide.")}
    options = {item.split("=")[0]: float(item.split("=")[1]) for item in settings if not item.startswith("guide.")}
    jobs = [(moves, white, guidance, options) for moves, white in pick(games, floor)]
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows = [row for game in pool.map(one_game, jobs, chunksize=2) for row in game]
    def summary(rows, name):
        n = len(rows)
        if not n:
            return
        log_weight = sum(math.log(max(w, 1e-6)) for _, w, _, _, _ in rows) / n
        missing = sum(w <= 0 for _, w, _, _, _ in rows) / n
        clip = lambda p: min(max(p, 1e-3), 1 - 1e-3)
        loss = -sum(math.log(clip(p)) if y else math.log(1 - clip(p)) for _, _, p, y, _ in rows) / n
        mid = [(p, y) for _, _, p, y, _ in rows if 0.05 <= p < 0.4]
        ratio = (sum(y for _, y in mid) / len(mid)) / (sum(p for p, _ in mid) / len(mid)) if mid else float("nan")
        print(f"{label:38s} {name:8s} n={n:6d} | log truth weight {log_weight:7.3f} | truth missing {missing:5.1%} | piece-loss log-loss {loss:.4f} | true/said at 5-40%: {ratio:.2f}")
    summary(rows, "all")
    summary([r for r in rows if r[0] >= 2000], "2000+")
