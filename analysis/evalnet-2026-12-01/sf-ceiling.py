#!/usr/bin/env python3
"""How much of a game's result Stockfish's judgement explains beyond the tuned evaluation -- the room a net has.

    PYTHONPATH=. python sf-ceiling.py DATA_DIR LINEAR_EVAL_JSON NAME=SCORE_DIR [NAME=SCORE_DIR ...] [--limit-shards N]

On the rows that carry a score in every SCORE_DIR (sf-label.py; e.g. static=... d6=...), with the
weights and held-out games of tune_eval: the held-out log loss of the tuned evaluation as it is,
and of logistic fits of the result on the tuned log-odds alone, with each score added, and with
all of them.  A score enters as itself and squashed (tanh), so the fit can bend it.
One-off analysis script, not repository code.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import torch

from sprint.train import eval_net
from sprint.train.data import load_team_ratings, split_by_game
from sprint.train.train import pick_device


def fitted_loss(inputs: torch.Tensor, target: torch.Tensor, weight: torch.Tensor, train: torch.Tensor,
                val: torch.Tensor) -> float:
    """Held-out weighted log loss of a logistic fit on the training rows."""
    scale = inputs[train].std(dim=0).clamp(min=1e-6)
    x = inputs / scale
    w = torch.zeros(x.shape[1], dtype=torch.float64, device=x.device, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, device=x.device, requires_grad=True)
    optimizer = torch.optim.LBFGS([w, b], max_iter=200, line_search_fn="strong_wolfe")
    bce = torch.nn.functional.binary_cross_entropy_with_logits

    def loss_on(rows: torch.Tensor) -> torch.Tensor:
        return (bce(x[rows] @ w + b, target[rows], reduction="none") * weight[rows]).sum() / weight[rows].sum()

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        loss = loss_on(train)
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        return float(loss_on(val))


def scores_of(data_dir: Path, folder: Path, limit: int | None) -> np.ndarray:
    """The scores of ``folder`` in the row order of load_rows; NO_SCORE for the rows of a shard without a file."""
    parts = []
    for path in sorted(data_dir.glob("pos-*.npz"))[:limit]:
        labels = folder / path.name.replace("pos-", "sf-").replace(".npz", ".npy")
        if labels.exists():
            parts.append(np.load(labels).astype(np.int16))
        else:
            with np.load(path) as shard:
                parts.append(np.full(len(shard["result"]), eval_net.NO_SCORE, dtype=np.int16))
    return np.concatenate(parts)


def main(argv: list[str]) -> int:
    limit = int(argv[argv.index("--limit-shards") + 1]) if "--limit-shards" in argv else None
    plain = [word for index, word in enumerate(argv) if not word.startswith("--") and argv[index - 1] != "--limit-shards"]
    data_dir, linear_path = Path(plain[0]).expanduser(), Path(plain[1]).expanduser()
    score_dirs = dict(word.split("=", 1) for word in plain[2:])
    device = pick_device(os.environ.get("DEVICE", "auto"))  # float64 fits: not on Apple's GPU
    arrays, names = eval_net.load_rows(data_dir, None, limit)
    scores = {name: scores_of(data_dir, Path(folder).expanduser(), limit) for name, folder in score_dirs.items()}
    ratings = load_team_ratings(data_dir / "teams.json", data_dir / "leaderboard.json")
    data = eval_net.tensors(arrays, eval_net.linear_from_file(linear_path, names), ratings, 1700.0, 300.0, device)
    known = np.ones(len(arrays["result"]), dtype=bool)
    for values in scores.values():
        known &= values != eval_net.NO_SCORE
    train, val = split_by_game(torch.from_numpy(arrays["game"]).to(device), 50)
    mask = torch.from_numpy(known).to(device)
    train, val = train[mask[train]], val[mask[val]]
    target, weight = data["target"].double(), data["weight"].double()
    base = data["base"].double()
    print(f"{int(known.sum())} of {len(known)} rows carry every score; {len(train)} to fit on, {len(val)} held out")
    bce = torch.nn.functional.binary_cross_entropy_with_logits
    as_is = float((bce(base[val], target[val], reduction="none") * weight[val]).sum() / weight[val].sum())
    print(f"tuned evaluation as it is              {as_is:.5f}")
    columns = {"tuned": [base, torch.tanh(base / 2.0)]}
    for name, values in scores.items():
        score = torch.from_numpy(values.astype(np.float64)).to(device)
        columns[name] = [score / 300.0, torch.tanh(score / 600.0)]
    sets = [("tuned", ["tuned"])] + [(f"tuned + {name}", ["tuned", name]) for name in scores] + [(name, [name]) for name in scores]
    if len(scores) > 1:
        sets.append(("tuned + " + " + ".join(scores), ["tuned", *scores]))
    first = None
    for label, members in sets:
        inputs = torch.stack([column for member in members for column in columns[member]], dim=1)
        loss = fitted_loss(inputs, target, weight, train, val)
        first = loss if first is None else first
        print(f"fit on {label:32s} {loss:.5f}  ({first - loss:+.5f} against the tuned fit)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
