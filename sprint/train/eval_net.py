#!/usr/bin/env python3
"""Fit the evaluation net: a correction to the tuned evaluation, learned from how arena games ended.

    python -m sprint.train.eval_net --data ~/fow/data/positions-sp62 --teams ~/fow/data/positions-sp62/teams.json \
        --leaderboard ~/fow/data/positions-sp62/leaderboard.json --linear ~/fow-sprint/runs/eval-v4/eval.json \
        --out ~/fow-sprint/runs/evalnet-a

The tuned evaluation (tune_eval) is a weighted sum; the net adds what a sum cannot say.  One hidden
layer of squared clipped units over the board -- a row of weights for every piece on every square,
from the mover's side -- and, with --dense, over the feature counts and the phase as well; one
output, added to the tuned evaluation's log-odds, which stay exactly as they are.  So the net
starts as "no change" and is fitted to the same rows, weights and held-out games as tune_eval.

--scores DIR (one sf-XXXXX.npy of Stockfish scores per shard) gives the hidden layer a second
output during the fit that has to predict that score: the layer then has to hold ordinary chess
judgement, while the output the search uses is still fitted to results alone.  A game has one
result and a hundred positions, so results alone teach a hidden layer to recognise games;
--result-grad below 1 lets less of the result's gradient into the layer (0: none, it learns from
the scores only and the results fit just the output weights).  --result-share below 1 goes
further and replaces part of every result by a teacher's forecast of it: a four-weight logistic
fit of the result on the tuned evaluation and Stockfish's score.  The teacher sees a search the
net does not have, and is too small to know a game from its positions.  --ahead K takes the
forecast K plies further on in the same game (the result itself where the game ends sooner): what
the net is then taught is where a position was heading in a real game under fog -- the men that
were lost two moves later to something nobody saw -- which is what a search of a few plies lacks.

--know-ratings tells the fit how much stronger the mover's team is than the other (their ladder
ratings, as an offset to the log-odds with one fitted scale; nothing of it is written to the net).
A game between unequal teams is won by the stronger one from almost any position, and a net left to
explain that from the board learns what strong teams' positions look like -- which predicts
results and says nothing about which of two moves is better.

Written to OUT: ``net.bin``, the integers the search library runs (sprint/search/evalnet.hpp), and
``report.json`` with the held-out log loss of the tuned evaluation alone, with the net after every
epoch, and with the net as the library computes it.
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

from sprint.train.data import load_team_ratings, split_by_game
from sprint.train.train import pick_device
from sprint.train.tune_eval import SCORE_PER_LOGIT, UNIT, EvalModel, row_weights

LOG = logging.getLogger("eval_net")
MAGIC = b"FOWNET1\0"
QA = 255          # a hidden unit's range [0, 1] as integers
QB = 1024         # scale of the output weights
DENSE_SHIFT = 6   # dense-input weights carry this many more bits than QA
DEN = QA * QA * QB
SCORE = int(SCORE_PER_LOGIT)
PIECE_ROWS = 12 * 64
DENSE_GAIN = 1.0 / 8.0  # the fit sees counts in eighths, so that its weights are of ordinary size
# What the 16-bit integers hold (at most 32 piece rows are added up in 16 bits).
PIECE_LIMIT, DENSE_LIMIT, BIAS_LIMIT, OUT_LIMIT = 1023 / QA, 32767 / (QA << DENSE_SHIFT), 32767 / QA, 32767 / QB
NO_SCORE = 32767  # sf-label.py: the row has no Stockfish score
ARRAYS = ("board", "feat", "phase", "result", "game", "white_team", "black_team", "left", "ply")


def load_rows(directory: Path, scores: Path | None = None, limit: int | None = None
              ) -> tuple[dict[str, np.ndarray], list[str]]:
    """Every row of every ``pos-*.npz`` and, under "sf", its score from ``scores`` (NO_SCORE where there is none)."""
    paths = sorted(directory.glob("pos-*.npz"))[:limit]
    if not paths:
        raise FileNotFoundError(f"no pos-*.npz in {directory}")
    parts: dict[str, list[np.ndarray]] = {key: [] for key in (*ARRAYS, "sf")}
    names: list[str] | None = None
    for path in paths:
        with np.load(path) as shard:
            found = [str(name) for name in shard["features"]]
            if names is not None and found != names:
                raise ValueError(f"{path.name} was built with other features")
            names = found
            for key in ARRAYS:
                parts[key].append(shard[key])
        rows = len(parts["result"][-1])
        labels = None if scores is None else scores / path.name.replace("pos-", "sf-").replace(".npz", ".npy")
        if labels is not None and labels.exists():
            found_scores = np.load(labels)
            if len(found_scores) != rows:
                raise ValueError(f"{labels.name} has {len(found_scores)} scores for {rows} rows")
            parts["sf"].append(found_scores.astype(np.int16))
        else:
            parts["sf"].append(np.full(rows, NO_SCORE, dtype=np.int16))
    return {key: np.concatenate(chunks) for key, chunks in parts.items()}, names or []


def linear_from_file(path: Path, names: list[str]) -> EvalModel:
    """The tuned evaluation of an ``eval.json`` as tune_eval's model over rows with features ``names``."""
    saved = json.loads(path.read_text())
    known = list(saved["features"])
    unknown = sorted(set(known) - set(names))
    if unknown:
        raise ValueError(f"{path}: fitted for features the rows do not have: {unknown}")
    flat = torch.tensor(saved["weights"], dtype=torch.float64) / (SCORE_PER_LOGIT * int(saved.get("unit", UNIT)))
    squares = 2 * 6 * 64
    if len(flat) != squares + 4 * len(known) + 2:
        raise ValueError(f"{path}: {len(flat)} weights for {len(known)} features")
    model = EvalModel(len(names))
    column = [names.index(name) for name in known]
    with torch.no_grad():
        model.piece.zero_()
        model.square.copy_(flat[:squares].reshape(2, 6, 64))
        for block, parameter in enumerate((model.own, model.other)):
            parameter.zero_()
            start = squares + 2 * block * len(known)
            parameter[:, column] = flat[start:start + 2 * len(known)].reshape(2, len(known)).to(torch.float32)
        model.tempo.copy_(flat[-2:])
    return model.requires_grad_(False)


class EvalNet(torch.nn.Module):
    """The correction as log-odds, and the Stockfish output that only the fit uses."""

    def __init__(self, hidden: int, dense: int, result_grad: float = 1.0, board: bool = True) -> None:
        super().__init__()
        # Without the board the hidden layer reads the dense inputs alone (the piece rows are written
        # as zeros): a third of the arithmetic in the search, if the counts say enough.
        self.board = board
        # How much of the result's gradient reaches the hidden layer: at 0 the layer learns from
        # Stockfish's scores alone and the results fit only the output weights on top of it.
        self.result_grad = result_grad
        if hidden % 16 or not 16 <= hidden <= 1024:
            raise ValueError(f"{hidden} hidden units: a multiple of 16 from 16 to 1024")
        # One row per board code and square, and a last row of nothing for empty squares.  The rows of
        # a full board add up to about one unit's range, so units start neither dead nor saturated.
        self.piece = torch.nn.Parameter(torch.empty(PIECE_ROWS + 1, hidden).uniform_(-0.1, 0.1))
        self.dense = torch.nn.Parameter(torch.empty(dense, hidden).uniform_(-0.02, 0.02))
        self.bias = torch.nn.Parameter(torch.full((hidden,), 0.5))
        self.out = torch.nn.Parameter(torch.zeros(hidden))  # no correction to begin with
        self.out_bias = torch.nn.Parameter(torch.zeros(()))
        self.aux = torch.nn.Linear(hidden, 1)
        self.register_buffer("squares", torch.arange(64))

    def hidden(self, board: torch.Tensor, dense: torch.Tensor) -> torch.Tensor:
        codes = board.to(torch.int64)
        index = torch.where(codes > 0, (codes - 1) * 64 + self.squares, torch.full_like(codes, PIECE_ROWS))
        total = self.bias.expand(len(board), -1)
        if self.board:
            total = total + torch.nn.functional.embedding_bag(index, self.piece, mode="sum", padding_idx=PIECE_ROWS)
        if self.dense.shape[0]:
            total = total + (dense.to(torch.float32) * DENSE_GAIN) @ self.dense
        return total.clamp(0.0, 1.0) ** 2

    def forward(self, board: torch.Tensor, dense: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(log-odds to add to the tuned evaluation, log-odds of Stockfish's verdict)."""
        units = self.hidden(board, dense)
        read = units if self.result_grad == 1.0 else self.result_grad * units + (1.0 - self.result_grad) * units.detach()
        return read @ self.out + self.out_bias, self.aux(units).squeeze(1)

    def clip(self) -> None:
        """Keeps every weight within what its integer form holds."""
        with torch.no_grad():
            self.piece.clamp_(-PIECE_LIMIT, PIECE_LIMIT)
            self.dense.clamp_(-DENSE_LIMIT / DENSE_GAIN, DENSE_LIMIT / DENSE_GAIN)
            self.bias.clamp_(-BIAS_LIMIT, BIAS_LIMIT)
            self.out.clamp_(-OUT_LIMIT, OUT_LIMIT)

    def integers(self) -> dict[str, np.ndarray]:
        """The library's form: piece [768][H], dense [D][H], bias [H], out [H] as int16, out_bias in centipawns."""
        def scaled(values: torch.Tensor, scale: float, limit: int) -> np.ndarray:
            return np.clip(np.rint(values.detach().cpu().double().numpy() * scale), -limit, limit).astype(np.int16)
        return {
            "piece": scaled(self.piece[:PIECE_ROWS] if self.board else torch.zeros_like(self.piece[:PIECE_ROWS]), QA, 1023),
            "dense": scaled(self.dense, DENSE_GAIN * (QA << DENSE_SHIFT), 32767),
            "bias": scaled(self.bias, QA, 32767),
            "out": scaled(self.out, QB, 32767),
            "out_bias": np.int32(round(float(self.out_bias.detach()) * SCORE)),
        }


def dense_inputs(feat: np.ndarray, phase: np.ndarray) -> np.ndarray:
    """The net's dense inputs for rows: the mover's counts, the other side's, the phase."""
    return np.concatenate([feat.astype(np.int8), phase.astype(np.int8)[:, None]], axis=1)


def integer_score(net: dict[str, np.ndarray], board: np.ndarray, dense: np.ndarray) -> np.ndarray:
    """The correction in centipawns exactly as the library computes it (evalnet.cpp), for rows."""
    rows, hidden = len(board), net["piece"].shape[1]
    piece = net["piece"].astype(np.int64)
    codes = board.astype(np.int64)
    total = np.zeros((rows, hidden), dtype=np.int64)
    for square in range(64):
        present = codes[:, square] > 0
        total[present] += piece[(codes[present, square] - 1) * 64 + square]
    total += net["bias"].astype(np.int64)
    if net["dense"].shape[0]:
        total += (dense.astype(np.int64) @ net["dense"].astype(np.int64) + (1 << (DENSE_SHIFT - 1))) >> DENSE_SHIFT
    units = np.clip(total, 0, QA)
    summed = (units * net["out"].astype(np.int64) * units).sum(axis=1)
    return (summed * SCORE + DEN // 2) // DEN + int(net["out_bias"])


def write_net(path: Path, net: dict[str, np.ndarray], names: list[str]) -> None:
    """``net`` (see EvalNet.integers) in the file the library reads; ``names`` are the features behind the dense inputs."""
    hidden, dense = net["piece"].shape[1], net["dense"].shape[0]
    if dense not in (0, 2 * len(names) + 1):
        raise ValueError(f"{dense} dense inputs for {len(names)} features")
    text = " ".join(names).encode() if dense else b""
    header = MAGIC + struct.pack("<4i", hidden, dense, int(net["out_bias"]), len(text))
    body = b"".join(np.ascontiguousarray(net[key], dtype="<i2").tobytes() for key in ("piece", "dense", "bias", "out"))
    path.write_bytes(header + body + text)


def read_net(path: Path) -> tuple[dict[str, np.ndarray], list[str]]:
    """The integers and feature names of a file written by write_net."""
    raw = path.read_bytes()
    if raw[:8] != MAGIC or len(raw) < 24:
        raise ValueError(f"{path}: not an evaluation net")
    hidden, dense, out_bias, text = struct.unpack("<4i", raw[8:24])
    counts = {"piece": PIECE_ROWS * hidden, "dense": dense * hidden, "bias": hidden, "out": hidden}
    if len(raw) != 24 + 2 * sum(counts.values()) + text:
        raise ValueError(f"{path}: {len(raw)} bytes for {hidden} hidden units and {dense} dense inputs")
    net: dict[str, np.ndarray] = {"out_bias": np.int32(out_bias)}
    offset = 24
    for key, count in counts.items():
        net[key] = np.frombuffer(raw, dtype="<i2", count=count, offset=offset).astype(np.int16)
        offset += 2 * count
    net["piece"], net["dense"] = net["piece"].reshape(PIECE_ROWS, hidden), net["dense"].reshape(dense, hidden)
    return net, raw[offset:].decode().split()


def teacher_logits(data: dict[str, torch.Tensor], train_rows: torch.Tensor) -> torch.Tensor:
    """Log-odds of the result for every row from a logistic fit, on the scored training rows, of the result
    on the tuned evaluation and Stockfish's score, each as it is and squashed.  Rows without a score are not
    to be read (the caller keeps their real result)."""
    kind = torch.float32 if data["base"].device.type == "mps" else torch.float64
    base, score = data["base"].to(kind), data["sf"].to(kind)
    inputs = torch.stack([base, torch.tanh(base / 2.0), score / SCORE_PER_LOGIT, torch.tanh(score / (2.0 * SCORE_PER_LOGIT))], dim=1)
    rows = train_rows[data["sf_known"][train_rows] > 0]
    inputs = inputs / inputs[rows].std(dim=0).clamp(min=1e-6)
    weights = torch.zeros(inputs.shape[1], dtype=kind, device=base.device, requires_grad=True)
    offset = torch.zeros((), dtype=kind, device=base.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([weights, offset], max_iter=200, line_search_fn="strong_wolfe")
    target, weight = data["target"][rows].to(kind), data["weight"][rows].to(kind)

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        losses = torch.nn.functional.binary_cross_entropy_with_logits(inputs[rows] @ weights + offset, target, reduction="none")
        loss = (losses * weight).sum() / weight.sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        return (inputs @ weights + offset).to(torch.float32)


def rating_edge(arrays: dict[str, np.ndarray], ratings: torch.Tensor, unknown: float = 1500.0) -> torch.Tensor:
    """The mover's team's rating less the other team's, in log-odds as the rating scale defines them."""
    def rating(team: np.ndarray) -> torch.Tensor:
        index = torch.from_numpy(team.astype(np.int64))
        return torch.where(index >= 0, ratings[index.clamp(min=0)], torch.full((len(index),), unknown))
    white_ahead = (rating(arrays["white_team"]) - rating(arrays["black_team"])) * (math.log(10.0) / 400.0)
    return torch.where(torch.from_numpy(arrays["ply"].astype(np.int64)) % 2 == 0, white_ahead, -white_ahead)


def fitted_scale(base: torch.Tensor, edge: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> float:
    """The multiple of ``edge`` that, added to ``base``, predicts the results best."""
    scale = torch.ones((), dtype=base.dtype, device=base.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([scale], max_iter=100, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        losses = torch.nn.functional.binary_cross_entropy_with_logits(base + scale * edge, target, reduction="none")
        loss = (losses * weight).sum() / weight.sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(scale.detach())


def forecast_target(data: dict[str, torch.Tensor], forecast: torch.Tensor, result_share: float, ahead: int) -> torch.Tensor:
    """What the fit aims at: the result, mixed with the forecast (log-odds, per row) of the position ``ahead``
    plies later in the same game.  ``ahead`` is even, so the mover is the same; a game that ends sooner has
    its result for a forecast.  Rows of a game follow each other in play order ("left" counts down)."""
    if ahead < 0 or ahead % 2:
        raise ValueError(f"--ahead {ahead}: an even number of plies")
    chance = torch.sigmoid(forecast)
    if ahead:
        later = (torch.arange(len(chance), device=chance.device) + ahead).clamp(max=len(chance) - 1)
        chance = torch.where(data["left"] > ahead, chance[later], data["target"])
    return result_share * data["target"] + (1.0 - result_share) * chance


def weighted_loss(logits: torch.Tensor, target: torch.Tensor, weight: torch.Tensor) -> tuple[float, float]:
    """(sum of weighted log losses, sum of weights)."""
    losses = torch.nn.functional.binary_cross_entropy_with_logits(logits, target, reduction="none")
    return float((losses * weight).sum()), float(weight.sum())


def held_out_loss(net: EvalNet, data: dict[str, torch.Tensor], rows: torch.Tensor, batch: int) -> dict[str, float]:
    """Weighted mean log loss over ``rows``: of the result with the net, and of Stockfish's verdict where known."""
    sums = {"net": [0.0, 0.0], "aux": [0.0, 0.0]}
    with torch.no_grad():
        for chunk in rows.split(batch):
            correction, verdict = net(data["board"][chunk], data["dense"][chunk])
            for key, logits, target, weight in (
                    ("net", data["base"][chunk] + correction, data["target"][chunk], data["weight"][chunk]),
                    ("aux", verdict, data["sf_target"][chunk], data["weight"][chunk] * data["sf_known"][chunk])):
                total, weights = weighted_loss(logits, target, weight)
                sums[key][0] += total
                sums[key][1] += weights
    return {key: total / max(weights, 1e-12) for key, (total, weights) in sums.items()}


def fit(net: EvalNet, data: dict[str, torch.Tensor], train_rows: torch.Tensor, val_rows: torch.Tensor, epochs: int,
        batch: int, lr: float, aux_weight: float, decay: float, seed: int) -> list[dict[str, float]]:
    """Adam over shuffled batches with a cosine learning rate; the held-out losses after every epoch."""
    optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=decay)
    steps = epochs * math.ceil(len(train_rows) / batch)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, steps)
    generator = torch.Generator(device=train_rows.device).manual_seed(seed)
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    aim = data.get("fit_target", data["target"])  # the results, or the results mixed with a teacher's forecast
    history = []
    for epoch in range(epochs):
        order = train_rows[torch.randperm(len(train_rows), device=train_rows.device, generator=generator)]
        for chunk in order.split(batch):
            correction, verdict = net(data["board"][chunk], data["dense"][chunk])
            weight = data["weight"][chunk]
            loss = (bce(data["base"][chunk] + correction, aim[chunk], reduction="none") * weight).sum() / weight.sum()
            if aux_weight > 0.0:
                known = weight * data["sf_known"][chunk]
                loss = loss + aux_weight * (bce(verdict, data["sf_target"][chunk], reduction="none") * known).sum() \
                    / known.sum().clamp(min=1e-6)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            schedule.step()
            net.clip()
        history.append(held_out_loss(net, data, val_rows, 4 * batch))
        LOG.info("epoch %d: held-out loss %.5f (Stockfish output %.5f)", epoch + 1, history[-1]["net"], history[-1]["aux"])
    return history


def tensors(arrays: dict[str, np.ndarray], linear: EvalModel, ratings: torch.Tensor, rating_centre: float,
            aux_scale: float, device: torch.device, batch: int = 262144) -> dict[str, torch.Tensor]:
    """The rows on ``device`` as the fit reads them, with the tuned evaluation's log-odds under "base"."""
    data = {"board": torch.from_numpy(arrays["board"]).to(device),
            "dense": torch.from_numpy(dense_inputs(arrays["feat"], arrays["phase"])).to(device)}
    data["target"] = torch.from_numpy(arrays["result"]).to(device).to(torch.float32) / 2.0
    data["weight"] = row_weights(torch.from_numpy(arrays["white_team"]).to(device),
                                 torch.from_numpy(arrays["black_team"]).to(device), ratings, rating_centre)
    score = torch.from_numpy(arrays["sf"]).to(device)
    data["sf_known"] = (score != NO_SCORE).to(torch.float32)
    data["sf"] = score.to(torch.float32) * data["sf_known"]
    data["fit_target"] = data["target"]  # what the fit aims the result output at (main may mix a forecast in)
    data["left"] = torch.from_numpy(arrays["left"].astype(np.int32)).to(device)
    data["sf_target"] = torch.sigmoid(score.to(torch.float32) / aux_scale) * data["sf_known"]
    linear = linear.to(device)
    feat, phase = torch.from_numpy(arrays["feat"]).to(device), torch.from_numpy(arrays["phase"]).to(device)
    with torch.no_grad():
        data["base"] = torch.cat([linear(data["board"][chunk], feat[chunk], phase[chunk])
                                  for chunk in torch.arange(len(feat), device=device).split(batch)])
    return data


def integer_loss(net: dict[str, np.ndarray], arrays: dict[str, np.ndarray], data: dict[str, torch.Tensor],
                 rows: torch.Tensor, batch: int = 65536) -> float:
    """Held-out loss with the correction computed as the library does."""
    total = weights = 0.0
    for chunk in rows.split(batch):
        index = chunk.cpu().numpy()
        score = integer_score(net, arrays["board"][index], dense_inputs(arrays["feat"][index], arrays["phase"][index]))
        correction = torch.from_numpy(score.astype(np.float32) / SCORE).to(chunk.device)
        part, weight = weighted_loss(data["base"][chunk] + correction, data["target"][chunk], data["weight"][chunk])
        total += part
        weights += weight
    return total / max(weights, 1e-12)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--teams", type=Path, required=True)
    parser.add_argument("--leaderboard", type=Path, required=True)
    parser.add_argument("--linear", type=Path, required=True, help="eval.json of the tuned evaluation the net corrects")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scores", type=Path, default=None, help="folder of sf-XXXXX.npy (sf-label.py)")
    parser.add_argument("--hidden", type=int, default=256)
    parser.add_argument("--dense", action="store_true", help="the feature counts and the phase are inputs too")
    parser.add_argument("--no-board", action="store_true", help="the dense inputs alone (with --dense): no piece rows")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=16384)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--decay", type=float, default=0.0)
    parser.add_argument("--aux-weight", type=float, default=1.0, help="weight of the Stockfish output's loss (with --scores)")
    parser.add_argument("--result-grad", type=float, default=1.0,
                        help="share of the result's gradient that reaches the hidden layer (with --scores)")
    parser.add_argument("--result-share", type=float, default=1.0,
                        help="share of the real result in what the net is fitted to; the rest is the teacher's forecast (with --scores)")
    parser.add_argument("--ahead", type=int, default=0,
                        help="plies ahead in the game at which the forecast is taken (even; with --result-share below 1)")
    parser.add_argument("--know-ratings", action="store_true",
                        help="the fit is told how much stronger the mover's team is (an offset; not part of the net)")
    parser.add_argument("--aux-scale", type=float, default=SCORE_PER_LOGIT, help="centipawns of Stockfish per unit of log-odds")
    parser.add_argument("--rating-centre", type=float, default=1700.0, help="weaker team's rating at half weight")
    parser.add_argument("--limit-shards", type=int, default=None)
    parser.add_argument("--holdout-every", type=int, default=50)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.manual_seed(args.seed)
    device = pick_device(args.device)

    arrays, names = load_rows(args.data.expanduser(), args.scores.expanduser() if args.scores else None, args.limit_shards)
    ratings = load_team_ratings(args.teams.expanduser(), args.leaderboard.expanduser())
    data = tensors(arrays, linear_from_file(args.linear.expanduser(), names), ratings, args.rating_centre,
                   args.aux_scale, device)
    train_rows, val_rows = split_by_game(torch.from_numpy(arrays["game"]).to(device), args.holdout_every)
    scored = float(data["sf_known"].mean())
    rating_scale = None
    if args.know_ratings:
        edge = rating_edge(arrays, ratings).to(device)
        rating_scale = fitted_scale(data["base"][train_rows], edge[train_rows], data["target"][train_rows], data["weight"][train_rows])
        plain = weighted_loss(data["base"][val_rows], data["target"][val_rows], data["weight"][val_rows])
        LOG.info("ratings: scale %.3f; the tuned evaluation without them: held-out loss %.5f", rating_scale, plain[0] / plain[1])
        data["base"] = data["base"] + rating_scale * edge
    aux_weight = args.aux_weight if args.scores is not None and scored > 0.0 else 0.0
    LOG.info("%d rows (%d held out), %.1f%% with a Stockfish score, %d features, device %s", len(arrays["game"]),
             len(val_rows), 100.0 * scored, len(names), device)

    report_teacher = None
    if args.result_share < 1.0:
        forecast = data["base"]  # without scores the tuned evaluation is its own teacher
        if scored > 0.0:
            forecast = torch.where(data["sf_known"] > 0, teacher_logits(data, train_rows), data["base"])
            with_teacher = weighted_loss(forecast[val_rows], data["target"][val_rows], data["weight"][val_rows])
            report_teacher = with_teacher[0] / with_teacher[1]
        data["fit_target"] = forecast_target(data, forecast, args.result_share, args.ahead)

    net = EvalNet(args.hidden, 2 * len(names) + 1 if args.dense else 0, args.result_grad if aux_weight > 0.0 else 1.0,
                  board=not (args.no_board and args.dense)).to(device)
    report: dict[str, Any] = {"rows": int(len(arrays["game"])), "held_out": int(len(val_rows)), "scored": scored,
                              "args": {key: (str(value) if isinstance(value, Path) else value)
                                       for key, value in vars(args).items()}}
    tuned = weighted_loss(data["base"][val_rows], data["target"][val_rows], data["weight"][val_rows])
    report["val_loss"] = {"tuned": tuned[0] / tuned[1]}
    report["rating_scale"] = rating_scale
    if report_teacher is not None:
        report["val_loss"]["teacher"] = report_teacher
        LOG.info("the teacher (tuned evaluation and Stockfish's score): held-out loss %.5f", report_teacher)
    LOG.info("the tuned evaluation alone: held-out loss %.5f", report["val_loss"]["tuned"])
    report["epochs"] = fit(net, data, train_rows, val_rows, args.epochs, args.batch, args.lr, aux_weight, args.decay,
                           args.seed)
    report["val_loss"]["net"] = report["epochs"][-1]["net"]
    # The same two losses on a sample of the rows the fit saw: how much of the gain is the games it knows.
    seen = train_rows[:: max(1, len(train_rows) // 1_000_000)]
    tuned = weighted_loss(data["base"][seen], data["target"][seen], data["weight"][seen])
    report["train_loss"] = {"tuned": tuned[0] / tuned[1], "net": held_out_loss(net, data, seen, 4 * args.batch)["net"]}
    integers = net.integers()
    report["val_loss"]["net_integers"] = integer_loss(integers, arrays, data, val_rows)
    report["at_limit"] = {key: float((np.abs(integers[key].astype(np.int64)) >= limit).mean())
                          for key, limit in (("piece", 1023), ("dense", 32767), ("bias", 32767), ("out", 32767))
                          if integers[key].size}
    LOG.info("held-out loss: tuned %.5f, with the net %.5f, as integers %.5f; on rows of the fit: tuned %.5f, with the net %.5f",
             report["val_loss"]["tuned"], report["val_loss"]["net"], report["val_loss"]["net_integers"],
             report["train_loss"]["tuned"], report["train_loss"]["net"])

    out = args.out.expanduser()
    out.mkdir(parents=True, exist_ok=True)
    write_net(out / "net.bin", integers, names)
    torch.save(net.state_dict(), out / "net.pt")
    (out / "report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
