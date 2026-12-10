#!/usr/bin/env python3
"""Did the base network memorise Greek Gift's games?  Its accuracy on games its own trainer held out.

    cd ~/fow-sprint/repo && PYTHONPATH=.:../runs/analysis/clone-2026-11-23 \
        ../.venv/bin/python ../runs/analysis/clone-2026-11-23/base_insample.py

The base run held out one game in 50 by ``sprint.train.data.split_by_game`` on the same stable game
number this dataset stores.  If the base was trained on the whole archive, every other Greek Gift
game here (test games included) was training data for it, so its test numbers are partly in-sample.
This compares the base network's top-1 on Greek Gift's decisions in the two groups of games.
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

import gglib
from sprint.train.data import split_by_game

HOLDOUT_EVERY = 50  # runs/box-v3-risk-128x10/config.json


def main() -> int:
    torch.set_num_threads(1)
    device = torch.device("mps")
    model = gglib.load_model(gglib.BASE_CHECKPOINT, device)
    report: dict[str, object] = {"holdout_every": HOLDOUT_EVERY}
    pooled: dict[str, list[np.ndarray]] = {"rank": [], "held": [], "game": []}
    for name in [gglib.split(part) for part in (sys.argv[1:] or ("train", "val", "test"))]:
        split = gglib.load_split(name)
        rows = split.targets
        _, held_rows = split_by_game(split.samples.tensors["game"], HOLDOUT_EVERY)
        held = np.zeros(len(split.samples), dtype=bool)
        held[held_rows.numpy()] = True
        rank = gglib.rank_rows(model, split.samples, rows, device)["rank"]
        pooled["rank"].append(rank)
        pooled["held"].append(held[rows])
        pooled["game"].append(split.rows["game"][rows])
        report[name] = {"base_held_out": gglib.accuracy(rank, held[rows]), "base_trained_on": gglib.accuracy(rank, ~held[rows])}
    rank, held, game = (np.concatenate(pooled[key]) for key in ("rank", "held", "game"))
    report["all"] = {
        "base_held_out": {**gglib.accuracy(rank, held), "games": int(len(np.unique(game[held]))),
                          "top1_ci95_by_game": gglib.game_bootstrap((rank[held] == 0).astype(float), game[held])},
        "base_trained_on": {**gglib.accuracy(rank, ~held), "games": int(len(np.unique(game[~held])))},
    }
    (gglib.RUNS / "base-insample.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
