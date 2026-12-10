#!/usr/bin/env python3
"""Check that the dataset rows are what the bot would see and score at play time.

    cd ~/fow-sprint/repo && PYTHONPATH=.:../runs/analysis/clone-2026-11-23 \
        ../.venv/bin/python ../runs/analysis/clone-2026-11-23/live_check.py --games 40

Replays validation games through ``sprint.bot.encoder.LiveEncoder`` (observations only) and, at each
of Greek Gift's decisions, compares the live inputs and legal moves with the stored row, and the
bot's own top move (``predict`` + ``move_scores``) with the rank computed from the stored row.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import chess
import numpy as np
import torch

import gglib
from sprint.bot.encoder import LiveEncoder
from sprint.bot.model_io import load_net, predict
from sprint.bot.net_bot import move_scores
from sprint.data import features as F
from sprint.starter_rules import FowBoard, observation

INPUTS = ("obs", "seen_type", "seen_age", "unseen_age", "lost_now", "own_moves", "rights", "captured", "clock", "ply")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--games", type=int, default=40)
    parser.add_argument("--split", default=gglib.split("val"))
    parser.add_argument("--checkpoint", type=Path, default=gglib.BASE_CHECKPOINT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    split = gglib.load_split(args.split)
    starts = np.concatenate([[0], np.cumsum(split.games["g_plies"])])
    wanted = {str(game_id): number for number, game_id in enumerate(split.games["g_id"][: args.games])}
    records = {}
    with gglib.GAMES.open(encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["id"] in wanted:
                records[record["id"]] = record
    model = load_net(args.checkpoint.expanduser())  # the bot's own loader
    device = torch.device("cpu")
    tensors = split.samples.tensors
    counts = {"decisions": 0, "input_mismatch": 0, "legal_mismatch": 0, "top_mismatch": 0, "bot_top1": 0}
    for game_id, number in wanted.items():
        record = records[game_id]
        side = record["side"] == "white"
        encoder = LiveEncoder(side)
        board = FowBoard()
        rows = np.arange(starts[number], starts[number + 1])
        stored = gglib.rank_rows(model, split.samples, rows, device)
        for ply, uci in enumerate(record["moves"]):
            encoder.observe(observation(board, side))
            move = chess.Move.from_uci(uci)
            if board.turn == side:
                row = int(rows[ply])
                assert bool(split.rows["target"][row])
                clock = record["clocks"][ply][0 if side else 1]
                live = encoder.inputs(clock)
                same = all(np.array_equal(np.asarray(live[name][0]).astype(np.float64),
                                          tensors[name][row].numpy().astype(np.float64)) for name in INPUTS)
                legal = encoder.legal_moves()
                live_legal = sorted({F.policy_index(m.from_square, m.to_square, side) for m in legal})
                low, high = int(split.samples.legal_ptr[row]), int(split.samples.legal_ptr[row + 1])
                stored_legal = split.samples.legal_flat[low:high].tolist()
                best = legal[int(move_scores(predict(model, live), legal, side).argmax())]
                counts["decisions"] += 1
                counts["input_mismatch"] += not same
                counts["legal_mismatch"] += live_legal != stored_legal
                counts["top_mismatch"] += (best == move) != (int(stored["rank"][ply]) == 0)
                counts["bot_top1"] += best == move
                encoder.record_move(move)
            board.push(move)
    print(json.dumps({"checkpoint": str(args.checkpoint), "split": args.split, "has_risk": bool(model.has_risk),
                      "has_hang": bool(model.has_hang), "games": len(wanted),
                      **{key: int(value) for key, value in counts.items()}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
