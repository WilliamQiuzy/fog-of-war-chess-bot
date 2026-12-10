"""How good the belief is at decision time, for belief settings given on the command line.

Replays saved games of matches through the candidate's belief (our side is A) with the weights the
search would use, and scores (a) the weight it gives the true position and (b) its chance that the
reply to the move played wins at least a minor piece by captures.
    PYTHONPATH=. python belief-score.py GAMES_PER_MATCH LABEL [guide.NAME=VALUE | NAME=VALUE]... -- MATCH...
"""
import os
WHO = os.environ.get("WHO", "A")  # the side whose belief is replayed
PATTERN = "pair*-a?.json" if WHO == "A" else "*.json"
import io, json, math, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import chess
import torch

TOP = 300
BIG = 300
SETTINGS: dict = {}

def one_game(job) -> list[tuple]:
    path, guidance, options = job
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    from sprint.search.testkit import key_to_fen
    from sprint.starter_rules import FowBoard
    torch.set_num_threads(1)
    import os
    model = load_net(Path.home() / "fow/runs" / os.environ.get("NET", "box-v3-risk-128x10") / "ckpt-best.pt")
    game = json.loads(Path(path).read_text())
    white = game["white"] == WHO
    side = "white" if white else "black"
    weights = pywrap.read_eval_weights(Path.home() / "fow/runs/eval-v1/eval.json")
    options = dict(options)
    size = int(options.pop("max_particles", 20000))  # the belief's cap is the player's, not a library option
    player = HybridPlayer(white, model, seed=1, threads=1, log=io.StringIO(), guidance=guidance, options=options,
                          eval_weights=weights, max_particles=size)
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
            keys = [key for key, _ in player.engine.particles()]
            weights = player.engine.search_weights()
            total = sum(weights)
            true_key = None
            order = sorted(range(len(keys)), key=lambda i: -weights[i])
            truth_fen = truth.fen()
            truth_weight = 0.0
            # the true position's share of the search weights
            stored = player.engine.weight_of(truth_fen)
            if stored > 0:
                true_board = truth.board_fen()
                for i in order:
                    if key_to_fen(keys[i]).split()[0] == true_board and key_to_fen(keys[i]).split()[1:4] == truth_fen.split()[1:4]:
                        truth_weight = weights[i] / total
                        break
                else:
                    for i in order:
                        if key_to_fen(keys[i]).split()[0] == true_board:
                            truth_weight = weights[i] / total
                            break
            after = truth.copy()
            after.push(played)
            true_big = pywrap.capture_gain(after.fen()) >= BIG
            big = covered = 0.0
            for i in order[:TOP]:
                board = chess.Board(key_to_fen(keys[i]))
                board.push(played)
                big += weights[i] * (pywrap.capture_gain(board.fen()) >= BIG)
                covered += weights[i]
            rows.append((len(keys), truth_weight, big / covered if covered else 0.0, true_big))
            player.record(played)
        truth.push(played)
    return rows

if __name__ == "__main__":
    split = sys.argv.index("--")
    games, label, settings, matches = int(sys.argv[1]), sys.argv[2], sys.argv[3:split], sys.argv[split + 1:]
    guidance = {item.split("=")[0][6:]: float(item.split("=")[1]) for item in settings if item.startswith("guide.")}
    options = {item.split("=")[0]: float(item.split("=")[1]) for item in settings if not item.startswith("guide.")}
    paths = [str(p) for match in matches for p in sorted((Path.home() / "fow/runs/arena" / match).glob(PATTERN))[:games]]
    with ProcessPoolExecutor(max_workers=10) as pool:
        rows = [row for game in pool.map(one_game, [(p, guidance, options) for p in paths], chunksize=2) for row in game]
    def summary(rows, name):
        n = len(rows)
        if not n:
            return
        log_weight = sum(math.log(max(w, 1e-6)) for _, w, _, _ in rows) / n
        missing = sum(w <= 0 for _, w, _, _ in rows) / n
        loss = -sum(math.log(min(max(p, 1e-3), 1 - 1e-3)) if y else math.log(1 - min(max(p, 1e-3), 1 - 1e-3)) for _, _, p, y in rows) / n
        mid = [(p, y) for _, _, p, y in rows if 0.05 <= p < 0.4]
        ratio = (sum(y for _, y in mid) / len(mid)) / (sum(p for p, _ in mid) / len(mid)) if mid else float("nan")
        print(f"{label:34s} {name:12s} n={n:6d} | log truth weight {log_weight:7.3f} | truth missing {missing:5.1%} | piece-loss log-loss {loss:.4f} | true/said where it said 5-40%: {ratio:.2f}")
    summary(rows, "all")
    summary([r for r in rows if r[0] >= 2000], "2000+")
    summary([r for r in rows if 20 <= r[0] < 2000], "20-1999")
