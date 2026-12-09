#!/usr/bin/env python3
"""Fit the tuned evaluation's weights to how arena games ended.

    python -m sprint.train.tune_eval --data ~/fow/data/positions --teams ~/fow/data/dataset/teams.json \
        --leaderboard ~/fow/data/leaderboard-X.json --out ~/fow/runs/eval-v1

The model is the evaluation itself (sprint/search/eval.hpp): piece-square
tables and feature weights for the two ends of a game, mixed by the phase of
the position.  Its output is read as the log-odds of the mover winning, so the
search's ``tanh(score / 600)`` is the expected result: a score is 300 times the
log-odds.  Rows are weighted by the strength of the weaker team in the game,
because what a feature is worth against a strong opponent is what matters.

Three fits are reported on the held-out games -- material alone, material and
squares, everything -- and the last is written to ``OUT/eval.json`` in the
units and order the library takes (``pywrap.read_eval_weights``).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sprint.train.data import load_team_ratings, split_by_game
from sprint.train.train import pick_device

LOG = logging.getLogger("tune_eval")
PIECES = ("pawn", "knight", "bishop", "rook", "queen", "king")
START_PIECE = (1.0, 3.2, 3.3, 5.0, 9.5, 0.0)  # in pawns; a pawn starts at START_PAWN log-odds
START_PAWN = 0.3
FULL_PHASE = 24.0
SCORE_PER_LOGIT = 300.0  # tanh(score / 600) = 2 * sigmoid(score / 300) - 1
UNIT = 16                # kEvalWeightUnit
STAGES = ("material", "squares", "all")
ARRAYS = ("board", "feat", "phase", "result", "game", "white_team", "black_team")


def without_features(feat: np.ndarray, names: list[str], dropped: list[str]) -> tuple[np.ndarray, list[str]]:
    """The feature rows (the mover's counts, then the other side's) and names with some features left out."""
    unknown = sorted(set(dropped) - set(names))
    if unknown:
        raise ValueError(f"cannot drop features the rows do not have: {unknown}")
    kept = [index for index, name in enumerate(names) if name not in dropped]
    columns = kept + [len(names) + index for index in kept]
    return np.ascontiguousarray(feat[:, columns]), [names[index] for index in kept]


def load_positions(directory: Path, limit: int | None = None) -> tuple[dict[str, np.ndarray], list[str]]:
    """Every row of every ``pos-*.npz`` in ``directory`` and the feature names they were built with."""
    paths = sorted(directory.glob("pos-*.npz"))[:limit]
    if not paths:
        raise FileNotFoundError(f"no pos-*.npz in {directory}")
    parts: dict[str, list[np.ndarray]] = {key: [] for key in ARRAYS}
    names: list[str] | None = None
    for path in paths:
        with np.load(path) as shard:
            found = [str(name) for name in shard["features"]]
            if names is not None and found != names:
                raise ValueError(f"{path.name} was built with other features")
            names = found
            for key in ARRAYS:
                parts[key].append(shard[key])
    return {key: np.concatenate(chunks) for key, chunks in parts.items()}, names or []


def row_weights(white_team: torch.Tensor, black_team: torch.Tensor, ratings: torch.Tensor,
                centre: float, unknown: float = 1500.0) -> torch.Tensor:
    """How much a row counts: more when the weaker of the two teams is still strong."""
    def rating(team: torch.Tensor) -> torch.Tensor:
        team = team.to(torch.int64)
        known = ratings.to(team.device)[team.clamp(min=0)]
        return torch.where(team >= 0, known, torch.full_like(known, unknown))
    weaker = torch.minimum(rating(white_team), rating(black_team))
    return 0.1 + torch.sigmoid((weaker - centre) / 100.0)


class EvalModel(torch.nn.Module):
    """The evaluation as log-odds: per game end, piece values, square offsets, two feature sets and a tempo."""

    def __init__(self, features: int) -> None:
        super().__init__()
        start = torch.tensor(START_PIECE) * START_PAWN
        self.piece = torch.nn.Parameter(start.repeat(2, 1))        # [end][piece type]
        self.square = torch.nn.Parameter(torch.zeros(2, 6, 64))    # [end][piece type][square], added to piece
        self.own = torch.nn.Parameter(torch.zeros(2, features))    # times the mover's features
        self.other = torch.nn.Parameter(torch.zeros(2, features))  # times the other side's
        self.tempo = torch.nn.Parameter(torch.zeros(2))
        self.register_buffer("mirror", torch.arange(64) ^ 56)

    def tables(self) -> torch.Tensor:
        """Value of every board code on every square, [end][13][64]: 0 empty, the mover's, the other side's."""
        psq = self.piece[:, :, None] + self.square
        return torch.cat([torch.zeros_like(psq[:, :1]), psq, -psq[:, :, self.mirror]], dim=1)

    def forward(self, board: torch.Tensor, feat: torch.Tensor, phase: torch.Tensor) -> torch.Tensor:
        tables = self.tables()
        squares = torch.arange(64, device=board.device)
        codes = board.to(torch.int64)
        count = self.own.shape[1]
        own, other = feat[:, :count].to(torch.float32), feat[:, count:].to(torch.float32)
        ends = [tables[end][codes, squares].sum(dim=1) + own @ self.own[end] + other @ self.other[end] + self.tempo[end]
                for end in range(2)]
        share = phase.to(torch.float32) / FULL_PHASE
        return share * ends[0] + (1.0 - share) * ends[1]

    def penalty(self, square_decay: float, end_decay: float) -> torch.Tensor:
        """Keeps squares that few games visit near their piece's value, and the two game ends near each other."""
        apart = sum(((group[0] - group[1]) ** 2).sum() for group in (self.piece, self.square, self.own, self.other))
        return square_decay * (self.square ** 2).sum() + end_decay * apart

    def flat_weights(self) -> list[int]:
        """The library's flat integer form (eval.hpp), in units of 1 / UNIT centipawns."""
        psq = (self.piece[:, :, None] + self.square).detach().cpu()
        groups = [psq.reshape(-1), self.own.detach().cpu().reshape(-1), self.other.detach().cpu().reshape(-1),
                  self.tempo.detach().cpu()]
        return [int(round(float(value) * SCORE_PER_LOGIT * UNIT)) for group in groups for value in group]


def trainable(model: EvalModel, stage: str) -> list[torch.nn.Parameter]:
    """The parameters a stage fits: material alone, then the squares, then everything."""
    groups = {"material": [model.piece, model.tempo], "squares": [model.piece, model.tempo, model.square],
              "all": list(model.parameters())}
    return groups[stage]


def loss_of(model: EvalModel, data: dict[str, torch.Tensor], rows: torch.Tensor, batch: int) -> float:
    """Weighted mean log loss over ``rows``."""
    total = weight = 0.0
    with torch.no_grad():
        for chunk in rows.split(batch):
            logits = model(data["board"][chunk], data["feat"][chunk], data["phase"][chunk])
            losses = torch.nn.functional.binary_cross_entropy_with_logits(logits, data["target"][chunk], reduction="none")
            total += float((losses * data["weight"][chunk]).sum())
            weight += float(data["weight"][chunk].sum())
    return total / max(weight, 1e-12)


def fit(model: EvalModel, data: dict[str, torch.Tensor], train_rows: torch.Tensor, stage: str, epochs: int,
        batch: int, lr: float, square_decay: float, end_decay: float, seed: int) -> None:
    """Adam over shuffled batches with a cosine learning rate."""
    optimizer = torch.optim.Adam(trainable(model, stage), lr=lr)
    steps = epochs * math.ceil(len(train_rows) / batch)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    generator = torch.Generator(device=train_rows.device).manual_seed(seed)
    for _ in range(epochs):
        order = train_rows[torch.randperm(len(train_rows), device=train_rows.device, generator=generator)]
        for chunk in order.split(batch):
            logits = model(data["board"][chunk], data["feat"][chunk], data["phase"][chunk])
            losses = torch.nn.functional.binary_cross_entropy_with_logits(logits, data["target"][chunk], reduction="none")
            weights = data["weight"][chunk]
            loss = (losses * weights).sum() / weights.sum() + model.penalty(square_decay, end_decay)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()


def describe(model: EvalModel, names: list[str]) -> dict[str, Any]:
    """The fitted weights in centipawns, for reading."""
    def cp(value: torch.Tensor) -> float:
        return round(float(value.detach()) * SCORE_PER_LOGIT, 1)
    return {
        "piece": {name: [cp(model.piece[0, i]), cp(model.piece[1, i])] for i, name in enumerate(PIECES)},
        "tempo": [cp(model.tempo[0]), cp(model.tempo[1])],
        "own": {name: [cp(model.own[0, i]), cp(model.own[1, i])] for i, name in enumerate(names)},
        "other": {name: [cp(model.other[0, i]), cp(model.other[1, i])] for i, name in enumerate(names)},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--teams", type=Path, required=True)
    parser.add_argument("--leaderboard", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=6, help="per stage")
    parser.add_argument("--batch", type=int, default=65536)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--square-decay", type=float, default=1e-5)
    parser.add_argument("--end-decay", type=float, default=1e-5)
    parser.add_argument("--rating-centre", type=float, default=1700.0, help="weaker team's rating at half weight")
    parser.add_argument("--drop", action="append", default=[], metavar="FEATURE",
                        help="fit without this feature (repeatable); the library gives it weight 0")
    parser.add_argument("--limit-shards", type=int, default=None)
    parser.add_argument("--holdout-every", type=int, default=50)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.manual_seed(args.seed)
    device = pick_device(args.device)

    arrays, names = load_positions(args.data.expanduser(), args.limit_shards)
    if args.drop:
        arrays["feat"], names = without_features(arrays["feat"], names, args.drop)
    ratings = load_team_ratings(args.teams.expanduser(), args.leaderboard.expanduser())
    data = {key: torch.from_numpy(arrays[key]).to(device) for key in ("board", "feat", "phase")}
    data["target"] = torch.from_numpy(arrays["result"]).to(device).to(torch.float32) / 2.0
    data["weight"] = row_weights(torch.from_numpy(arrays["white_team"]).to(device),
                                 torch.from_numpy(arrays["black_team"]).to(device), ratings, args.rating_centre)
    train_rows, val_rows = split_by_game(torch.from_numpy(arrays["game"]).to(device), args.holdout_every)
    LOG.info("%d rows (%d held out), %d features, device %s", len(arrays["game"]), len(val_rows), len(names), device)

    model = EvalModel(len(names)).to(device)
    report: dict[str, Any] = {"rows": int(len(arrays["game"])), "held_out": int(len(val_rows)), "args": {
        key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()}}
    mean = float((data["target"][val_rows] * data["weight"][val_rows]).sum() / data["weight"][val_rows].sum())
    report["val_loss"] = {"constant": -(mean * math.log(mean) + (1 - mean) * math.log(1 - mean))}
    for stage in STAGES:
        fit(model, data, train_rows, stage, args.epochs, args.batch, args.lr, args.square_decay, args.end_decay,
            args.seed)
        report["val_loss"][stage] = loss_of(model, data, val_rows, args.batch)
        LOG.info("after %s: held-out loss %.5f", stage, report["val_loss"][stage])
    report["train_loss"] = loss_of(model, data, train_rows[:: max(1, len(train_rows) // 2_000_000)], args.batch)
    report["weights_cp"] = describe(model, names)

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    (out / "eval.json").write_text(json.dumps({"features": names, "unit": UNIT, "weights": model.flat_weights()}) + "\n")
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
