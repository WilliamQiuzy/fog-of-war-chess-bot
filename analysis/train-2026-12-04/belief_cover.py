#!/usr/bin/env python3
"""What did OUR belief say of hidden cover?  Our ladder games replayed through the live bot's belief alone.

    PYTHONPATH=~/fow-sprint/repo FOW_SEARCH_LIBRARY=~/fow-sprint/libs/s6/libfowsearch.dylib \
        python belief_cover.py OURS_DIR REPLAYS OUT_JSONL [VERSION=12] [SECONDS=480] [FRONT=400]

ruler_mines.py: what is left of our walk-ins after the adviser is captures into a cover nobody has seen.  The
network's `danger` head rates those squares 0.77-0.92 (insight.py) and the search takes all the same -- so
either the particles do not hold the cover (the belief is wrong and could be told) or they do and the move
looked right all the same.  This replays the games of OURS_DIR (a ruler set of our own games: selection.json
names them, REPLAYS holds the moves and clocks) through HybridPlayer's belief, no search, and writes for every
decision of ours the share of the belief's weight (its FRONT heaviest particles) in which an enemy man attacks
each square -- 64 numbers in the true board's squares -- with the particle count, the front's coverage and the
weight on the true board; and the same share over the 16 heaviest particles alone, which is all the engine
adviser is shown.  The reader (belief_cover_read.py) puts the truth labels and the head beside them.

The replayed belief is the live bot's method with another random draw, not its very particles.  One process,
one thread; SECONDS ends it between games; a rerun skips games already in OUT_JSONL.  One-off analysis script.
"""
from __future__ import annotations

import io
import json
import random
import sys
import time
from pathlib import Path

import chess

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "enginebelief-2026-12-03"))
from e1x import ROOT, SCALE, V10  # noqa: E402 - the live bot's options, as the offline tests replay it

US = "<team-player-id>"
ADVISER = 16   # engine_particles of the live bot


def attacked_share(particles: list[tuple[str, float]], enemy: chess.Color, front: int) -> tuple[list[float], float, list[float], float]:
    """Per square, the weight share of the heaviest particles in which an ``enemy`` man attacks it, and their coverage:
    over the ``front`` heaviest, and over the ADVISER heaviest alone (what the engine adviser is shown)."""
    total = sum(weight for _, weight in particles) or 1.0
    head = sorted(particles, key=lambda item: -item[1])[:front]
    inside = sum(weight for _, weight in head) or 1.0
    few = sum(weight for _, weight in head[:ADVISER]) or 1.0
    share, narrow = [0.0] * 64, [0.0] * 64
    for place, (key, weight) in enumerate(head):
        board = chess.Board(None)
        for square, symbol in enumerate(key.split("/", 1)[0]):
            if symbol.isalpha():
                board.set_piece_at(square, chess.Piece.from_symbol(symbol))
        mask = 0
        for square in chess.scan_forward(board.occupied_co[enemy]):
            mask |= board.attacks_mask(square)
        for square in chess.scan_forward(mask):
            share[square] += weight
            if place < ADVISER:
                narrow[square] += weight
    return [round(value / inside, 4) for value in share], inside / total, [round(value / few, 4) for value in narrow], few / total


def main() -> None:
    import torch
    from sprint.bot.hybrid_bot import HybridPlayer
    from sprint.bot.model_io import load_net
    from sprint.data.build_dataset import _walk
    from sprint.data.replay_store import _shard_paths, iter_shard_records
    from sprint.search import pywrap
    from sprint.starter_rules import FowBoard

    ours, replays, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    version = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    limit = float(sys.argv[5]) if len(sys.argv) > 5 else 480.0
    front = int(sys.argv[6]) if len(sys.argv) > 6 else 400
    torch.set_num_threads(1)
    wanted = set(json.loads((ours / "selection.json").read_text())["games"])
    records = {}
    for shard in _shard_paths(replays, "compact"):
        for record in iter_shard_records(shard):
            if record.get("id") in wanted and record["id"] not in records:
                white = record.get("whitePlayerId") == US
                if (record.get("whiteVersion") if white else record.get("blackVersion")) == version:
                    records[record["id"]] = record
    done = {json.loads(line)["id"] for line in out_path.open()} if out_path.exists() else set()
    todo = sorted(game for game in records if game not in done)
    random.Random(29).shuffle(todo)
    print(f"{len(records)} games of v{version} in {ours.name}, {len(done & set(records))} done, {len(todo)} to do; front {front}, {limit:.0f} s", flush=True)
    model = load_net(ROOT / "runs/box-v3-risk-128x10/ckpt-best.pt")
    weights = pywrap.read_eval_weights(ROOT / "runs/eval-v4/eval.json")
    opponent = pywrap.read_opponent_net(str(ROOT / "runs/opp-a/opp.bin"))
    started, games, decisions = time.time(), 0, 0
    with out_path.open("a") as out:
        for game in todo:
            if time.time() - started > limit:
                break
            record = records[game]
            white = record.get("whitePlayerId") == US
            player = HybridPlayer(white, model, seed=1, threads=1, log=io.StringIO(), budget_scale=SCALE, options=dict(V10),
                                  guidance={"weight_strength": 0.0}, eval_weights=weights, opponent_net=opponent)
            truth, moves, clocks = FowBoard(), record["moves"], record["clocks"]
            rows = []
            for ply, (_, frame, move) in enumerate(_walk(moves)):
                if ply:
                    truth.push(chess.Move.from_uci(moves[ply - 1]))
                if move is None or truth.king(True) is None or truth.king(False) is None:
                    break
                player.observe(frame.white if white else frame.black)
                if (ply % 2 == 0) != white:
                    continue
                clock = clocks[ply][0 if white else 1]
                player._clock, player._outputs = clock, None
                player._update_belief(clock)
                if player.engine is None:
                    break
                particles = player.engine.particles()
                total = sum(weight for _, weight in particles) or 1.0
                share, coverage, narrow, few = attacked_share(particles, not white, front)
                rows.append({"id": game, "ply": ply, "white": white, "particles": len(particles), "coverage": round(coverage, 4),
                             "truth": round(player.engine.weight_of(truth.fen()) / total, 6), "attacked": share,
                             "attacked16": narrow, "coverage16": round(few, 4)})
                player.record(chess.Move.from_uci(moves[ply]))
            for row in rows:
                out.write(json.dumps(row) + "\n")
            out.flush()
            games, decisions = games + 1, decisions + len(rows)
            print(f"{games} {game}: {len(rows)} decisions, {time.time() - started:.0f} s", flush=True)
    print(f"games {games}, decisions {decisions}, {time.time() - started:.0f} s")


if __name__ == "__main__":
    main()
