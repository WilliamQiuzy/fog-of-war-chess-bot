#!/usr/bin/env python3
"""A bot that plays the network's move prior directly, with no search.

    python -m sprint.bot.net_bot --checkpoint runs/v0/ckpt-best.pt

It exists to measure how much the trained prior is worth on its own and to
exercise the live-inference path; the search bot is the one meant to compete.
"""
from __future__ import annotations

import argparse
import random
from pathlib import Path

import chess
import numpy as np
import torch

from sprint.bot import protocol
from sprint.bot.encoder import LiveEncoder
from sprint.bot.model_io import load_net, predict
from sprint.data import features as F
from sprint.train.model import FogNet

_PROMOTION_ROW = {chess.QUEEN: 0, chess.ROOK: 1, chess.BISHOP: 2, chess.KNIGHT: 3}


def move_scores(outputs: dict[str, np.ndarray], legal: list[chess.Move], side: chess.Color) -> np.ndarray:
    """One logit per legal move; promotions to the same square share the from-to logit plus a piece term."""
    scores = np.empty(len(legal), dtype=np.float64)
    for index, move in enumerate(legal):
        scores[index] = outputs["policy"][F.policy_index(move.from_square, move.to_square, side)]
        if move.promotion:
            column = outputs["promo"][:, F.canonical_square(move.to_square, side)]
            shifted = column - column.max()
            log_probs = shifted - np.log(np.exp(shifted).sum())
            scores[index] += log_probs[_PROMOTION_ROW[move.promotion]]
    return scores


class NetPlayer:
    """Play from the policy head: sampled for the first ``sample_moves`` own moves, greedy after.

    Sampling early keeps games varied (a deterministic bot can be prepared
    against); ``sample_moves=None`` samples for the whole game.
    """

    def __init__(
        self,
        side: chess.Color,
        model: FogNet,
        temperature: float = 0.0,
        seed: int | None = None,
        sample_moves: int | None = None,
    ) -> None:
        self._encoder = LiveEncoder(side)
        self._model = model
        self._temperature = temperature
        self._sample_moves = sample_moves
        self._played = 0
        self._rng = random.Random(seed)

    def observe(self, view: str) -> None:
        self._encoder.observe(view)

    def choose(self, clock: float) -> chess.Move:
        legal = self._encoder.legal_moves()
        scores = move_scores(predict(self._model, self._encoder.inputs(clock)), legal, self._encoder.side)
        sampling = self._sample_moves is None or self._played < self._sample_moves
        if self._temperature <= 0 or not sampling:
            return legal[int(scores.argmax())]
        weights = np.exp((scores - scores.max()) / self._temperature)
        return self._rng.choices(legal, weights=weights.tolist())[0]

    def record(self, move: chess.Move) -> None:
        self._played += 1
        self._encoder.record_move(move)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--sample-moves", type=int, default=None,
                        help="sample only this many own moves, then play greedily (default: always sample)")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    model = load_net(args.checkpoint.expanduser())
    protocol.run(
        lambda side, base, increment: NetPlayer(side, model, args.temperature, args.seed, args.sample_moves)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
