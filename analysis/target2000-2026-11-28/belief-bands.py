#!/usr/bin/env python3
"""Does the belief hold the true position as well when we are ahead as when the material is level?

    PYTHONPATH=~/fow-sprint/repo python belief-bands.py OUT.jsonl [GAMES=40] [SEED=1] [GAME_ID ...]

Version-10 ladder games against opponents rated 1700 or more are replayed through the live bot's
belief alone (no search): before each of our moves from ply 12 on, the number of particles, the
share of the belief's weight on the true position, its rank, and the weight the belief puts on
the true square of each of the other side's queen and rooks.  One line per decision with the
band of our settled material (see king-bands.py).  One process, a few seconds per game.
One-off analysis script.
"""
from __future__ import annotations

import io
import json
import random
import sys
import time
from pathlib import Path

import chess

ROOT = Path.home() / "fow-sprint"
V10 = {"aversion": 3, "belief_particles": 40000, "deepen_fraction": 0.15, "late_reduction": 1, "loss_tolerance": 0, "null_reduction": 2,
       "partial_second": 1, "prior_bonus": 0.15, "prior_check_weight": 0.4, "prior_eval_strength": 0.75, "prior_floor": 0.05,
       "prior_threads": 4, "risk_rule": 2, "risk_strength": 1, "time_base": 1.2, "time_cap": 12, "time_share": 0.05, "tt_megabytes": 64,
       "unaware": 0.3, "weight_strength": 0}
VALUE = ((chess.PAWN, 1), (chess.KNIGHT, 3), (chess.BISHOP, 3), (chess.ROOK, 5), (chess.QUEEN, 9))
FIRST = 12


def balance(board: chess.Board) -> int:
    return sum(value * (len(board.pieces(kind, chess.WHITE)) - len(board.pieces(kind, chess.BLACK))) for kind, value in VALUE)


def band(own: int) -> str:
    return "behind 2+" if own <= -2 else "ahead 2+" if own >= 2 else "level"


def one(path: Path, model, weights, opponent) -> list[dict]:
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.starter_rules import FowBoard
    game = json.loads(path.read_text())
    white = game["white"] == "Preface"
    side = "white" if white else "black"
    frames = game["frames"]
    player = HybridPlayer(white, model, seed=1, threads=2, log=io.StringIO(), options=dict(V10), eval_weights=weights, opponent_net=opponent)
    truth = FowBoard()
    settled = quiet = 0
    rows = []
    for t, frame in enumerate(frames):
        if t:
            move = chess.Move.from_uci(frame["move"])
            capture = truth.is_capture(move)
            truth.push(move)
            quiet = 0 if capture else quiet + 1
            if quiet >= 2:
                settled = balance(truth)
        if truth.king(True) is None or truth.king(False) is None or t + 1 >= len(frames):
            break
        player.observe(frame[side])
        if (t % 2 == 0) != white:
            continue
        clock = frame["clocks"][0 if white else 1]
        player._clock, player._outputs = clock, None
        player._update_belief(clock)
        if t >= FIRST:
            engine = player.engine
            particles = engine.particles()
            total = sum(w for _, w in particles) or 1.0
            weight = engine.weight_of(truth.fen())
            heavy = {}
            for kind in (chess.QUEEN, chess.ROOK):
                for square in truth.pieces(kind, not white):
                    symbol = chess.Piece(kind, not white).symbol()
                    held = sum(w for key, w in particles if key.split("/")[0][square] == symbol) / total
                    heavy.setdefault(chess.piece_name(kind), []).append([frame[side][square] != "?", round(held, 4)])
            rows.append({"id": path.stem, "ply": t, "band": band(settled if white else -settled), "particles": len(particles),
                         "truth": round(weight / total, 6) if weight > 0 else 0.0,
                         "rank": 1 + sum(1 for _, w in particles if w > weight) if weight > 0 else None, "heavy": heavy,
                         "top": round(max(w for _, w in particles) / total, 6) if particles else None})
        player.record(chess.Move.from_uci(frames[t + 1]["move"]))
    return rows


def main() -> None:
    import torch
    from sprint.bot.model_io import load_net
    from sprint.search import pywrap
    out = Path(sys.argv[1])
    count = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    seed = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    torch.set_num_threads(1)
    rating = {p["name"]: p.get("rating") or 1500.0 for p in json.loads(sorted(ROOT.glob("data/leaderboard-*.json"))[-1].read_text())["players"]}
    paths = []
    for path in sorted((ROOT / "data/ladder/games").glob("*.json")):
        g = json.loads(path.read_text())
        white = g["white"] == "Preface"
        if (g["whiteVersion"] if white else g["blackVersion"]) == 10 and rating.get(g["black"] if white else g["white"], 0) >= 1700:
            paths.append(path)
    random.Random(seed).shuffle(paths)
    only = sys.argv[4:]
    if only:                                              # these games, in the order given
        paths = [ROOT / "data/ladder/games" / f"{name}.json" for name in only]
        count = len(paths)
    model = load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt")
    weights = pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json")
    opponent = pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin"))
    started = time.time()
    with out.open("a") as sink:
        for index, path in enumerate(paths[:count]):
            rows = one(path, model, weights, opponent)
            for row in rows:
                sink.write(json.dumps(row) + "\n")
            sink.flush()
            print(f"{index + 1}/{count} {path.stem}: {len(rows)} decisions, {time.time() - started:.0f} s so far", flush=True)


if __name__ == "__main__":
    main()
