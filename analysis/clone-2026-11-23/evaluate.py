#!/usr/bin/env python3
"""Held-out move-prediction numbers for the base network and one or more clones.

    cd ~/fow-sprint/repo && PYTHONPATH=.:../runs/analysis/clone-2026-11-23 \
        ../.venv/bin/python ../runs/analysis/clone-2026-11-23/evaluate.py \
        --net clone=~/fow-sprint/runs/gg-clone/ckpt-best.pt --out ~/fow-sprint/runs/gg-clone/metrics.json

For every network: top-1 and top-3 on Greek Gift's own decisions in the test games (the bot's
move scoring over the legal moves), split by material, phase and version, and the same on
Knight Vision's decisions from the same period.  For every clone, also its top-1 where the base
network's top move is not the move played.  Per-decision ranks are saved beside the metrics.
"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import torch

import gglib

LOG = logging.getLogger("evaluate")
LEVEL_MATERIAL = 2
PHASES = (("ply<20", 0, 20), ("ply20-59", 20, 60), ("ply60+", 60, 10**9))


def with_interval(rank: np.ndarray, game: np.ndarray, mask: np.ndarray | None = None) -> dict[str, Any]:
    """Top-1/top-3 with counts and 95% intervals from resampling whole games."""
    chosen, games = (rank, game) if mask is None else (rank[mask], game[mask])
    report: dict[str, Any] = gglib.accuracy(chosen)
    if len(chosen):
        report["games"] = int(len(np.unique(games)))
        report["top1_ci95_by_game"] = gglib.game_bootstrap((chosen == 0).astype(float), games)
        report["top3_ci95_by_game"] = gglib.game_bootstrap((chosen < 3).astype(float), games)
    return report


def breakdown(rank: np.ndarray, meta: dict[str, np.ndarray]) -> dict[str, Any]:
    """Accuracy of one network over the usual slices of one set of decisions."""
    level = np.abs(meta["material"]) <= LEVEL_MATERIAL
    game = meta["game"]
    return {
        "overall": with_interval(rank, game),
        "level_material": with_interval(rank, game, level),
        "ahead_3plus": gglib.accuracy(rank, meta["material"] > LEVEL_MATERIAL),
        "behind_3plus": gglib.accuracy(rank, meta["material"] < -LEVEL_MATERIAL),
        "phase": {name: with_interval(rank, game, (meta["ply"] >= low) & (meta["ply"] < high)) for name, low, high in PHASES},
        "ply20+": with_interval(rank, game, meta["ply"] >= 20),
        "version": {str(int(version)): with_interval(rank, game, meta["version"] == version)
                    for version in np.unique(meta["version"])},
        "color": {"white": gglib.accuracy(rank, meta["color"] == 1), "black": gglib.accuracy(rank, meta["color"] == 0)},
        "mover_result": {name: gglib.accuracy(rank, meta["result"] == code)
                         for code, name in enumerate(("lost", "drew", "won"))},
    }


def evaluate_set(name: str, nets: dict[str, torch.nn.Module], device: torch.device) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    split = gglib.load_split(name)
    rows = split.targets
    meta = {key: values[rows] for key, values in split.rows.items()}
    report: dict[str, Any] = {"games": int(len(split.games["g_id"])), "decisions": int(len(rows)),
                              "first_created": min(split.games["g_created"].tolist()),
                              "last_created": max(split.games["g_created"].tolist())}
    arrays: dict[str, np.ndarray] = {f"{name}/{key}": meta[key] for key in ("game", "ply", "material", "version", "color", "result")}
    results = {}
    for label, model in nets.items():
        results[label] = gglib.rank_rows(model, split.samples, rows, device)
        arrays[f"{name}/rank/{label}"] = results[label]["rank"]
        arrays[f"{name}/ce/{label}"] = results[label]["ce"]
        report[label] = breakdown(results[label]["rank"], meta)
        report[label]["mean_cross_entropy"] = float(results[label]["ce"].mean())
        LOG.info("%s %s: %s", name, label, json.dumps(report[label]["overall"]))
    base_rank = results["base"]["rank"]
    base_wrong = base_rank != 0
    for label in nets:
        if label == "base":
            continue
        rank = results[label]["rank"]
        gain = (rank == 0).astype(float) - (base_rank == 0).astype(float)
        report[label]["vs_base"] = {
            "where_base_top_move_differs": with_interval(rank, meta["game"], base_wrong),
            "where_base_top_move_matches": with_interval(rank, meta["game"], ~base_wrong),
            "same_top_from_to_as_base": float((results[label]["top"] == results["base"]["top"]).mean()),
            "top1_gain": float(gain.mean()),
            "top1_gain_ci95_by_game": gglib.game_bootstrap(gain, meta["game"]),
            "top1_gain_level_material": float(gain[np.abs(meta["material"]) <= LEVEL_MATERIAL].mean()),
            "top1_gain_ply20+": float(gain[meta["ply"] >= 20].mean()),
            "top1_gain_ply20+_ci95_by_game": gglib.game_bootstrap(gain[meta["ply"] >= 20], meta["game"][meta["ply"] >= 20]),
        }
    return report, arrays


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--net", action="append", default=[], metavar="LABEL=CHECKPOINT")
    parser.add_argument("--sets", nargs="+", default=None,
                        help="split folders under this team's data folder (default: its test split); "
                             "a relative path such as ../gg-clone/gg-test names another team's split")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    torch.set_num_threads(2)
    device = torch.device(args.device)
    paths = {"base": gglib.BASE_CHECKPOINT}
    for item in args.net:
        label, _, path = item.partition("=")
        paths[label] = Path(path).expanduser()
    nets = {label: gglib.load_model(path, device) for label, path in paths.items()}
    report: dict[str, Any] = {"checkpoints": {label: str(path) for label, path in paths.items()},
                              "scoring": "rank of the move played among the legal moves by policy logit plus promotion "
                                         "log-probability (sprint.bot.net_bot.move_scores); top1 = rank 0, top3 = rank < 3",
                              "level_material": f"|mover's material - opponent's| <= {LEVEL_MATERIAL} on the true board (P1 N3 B3 R5 Q9)",
                              "phase": "ply = 0-based game ply of the decision (both sides' moves counted)"}
    arrays: dict[str, np.ndarray] = {}
    for name in args.sets or [gglib.split("test")]:
        report[name], more = evaluate_set(name, nets, device)
        arrays.update(more)
    out = args.out.expanduser()
    out.write_text(json.dumps(report, indent=1) + "\n")
    np.savez_compressed(out.with_name(out.stem + "-ranks.npz"), **{key.replace("/", "__"): value for key, value in arrays.items()})
    LOG.info("wrote %s", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
