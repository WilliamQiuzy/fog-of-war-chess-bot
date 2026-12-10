#!/usr/bin/env python3
"""Does the team repeat itself?  Agreement among its decisions that share everything it had been shown.

    cd ~/fow-sprint/repo && CLONE_TEAM=kv PYTHONPATH=.:../runs/analysis/clone-2026-11-23 \
        ../.venv/bin/python ../runs/analysis/clone-2026-11-23/determinism.py --net clone=~/fow-sprint/runs/kv-clone/ckpt-best.pt

Part A (all games, no network involved).  Decisions are grouped by (team version, colour, full
observation history, own-move history) - the ``hist`` hash stored by the dataset builder.  For
every decision in a group of two or more: how often a random other decision of the group is the
same move, and how often the most common move of the others is the move played (a leave-one-out
lookup table).  The same two numbers are then computed for the same decisions when the group is
defined by the network's inputs instead (everything the net is given except the clock), with
and without the version: the drop from the first to those is what the input summary loses.

Part B (held out).  A table from the training games predicts validation decisions whose full
history occurred in training; the networks are scored on exactly those decisions.

Part C (with ``--test-ranks``).  On the test games: the table (training + validation games) where
the full history was seen before, a network's top move elsewhere.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

import gglib

INPUT_FIELDS = ("obs", "seen_type", "seen_age", "unseen_age", "lost_now", "own_moves", "rights", "captured", "ply")
PHASES = (("ply<8", 0, 8), ("ply8-19", 8, 20), ("ply20-59", 20, 60), ("ply60+", 60, 10**9), ("ply20+", 20, 10**9))


def input_keys(split: gglib.Split, rows: np.ndarray) -> np.ndarray:
    """64-bit hash of the network's inputs, clock excluded, per decision."""
    tensors = split.samples.tensors
    fields = [np.ascontiguousarray(tensors[name].numpy()[rows]).reshape(len(rows), -1) for name in INPUT_FIELDS]
    keys = np.empty(len(rows), dtype=np.uint64)
    for index in range(len(rows)):
        digest = hashlib.blake2b(digest_size=8)
        for field in fields:
            digest.update(field[index].tobytes())
        keys[index] = int.from_bytes(digest.digest(), "big")
    return keys


def decisions(name: str) -> dict[str, np.ndarray]:
    split = gglib.load_split(name)
    rows = split.targets
    tensors = split.samples.tensors
    move = (tensors["move_from"].numpy()[rows].astype(np.int64) * 64 + tensors["move_to"].numpy()[rows]) * 8 \
        + tensors["promo"].numpy()[rows]
    return {"hist": split.rows["hist"][rows], "inputs": input_keys(split, rows), "version": split.rows["version"][rows].astype(np.int64),
            "color": split.rows["color"][rows], "ply": split.rows["ply"][rows], "game": split.rows["game"][rows], "move": move,
            "row": rows}


def group_ids(*columns: np.ndarray) -> np.ndarray:
    """Dense group number per decision for the combination of ``columns``."""
    stacked = np.stack([column.astype(np.uint64) for column in columns], axis=1)
    _, inverse = np.unique(stacked, axis=0, return_inverse=True)
    return inverse.reshape(-1)


def leave_one_out(group: np.ndarray, move: np.ndarray) -> dict[str, np.ndarray]:
    """Per decision: group size, share of the group's other decisions with the same move, and whether
    the most common move among the others is this move (a tie counts one half)."""
    size = np.bincount(group)
    pair, pair_of = np.unique(group.astype(np.int64) * 40000 + move, return_inverse=True)
    pair_count = np.bincount(pair_of)
    pair_group = pair // 40000
    order = np.lexsort((-pair_count, pair_group))
    sorted_group, sorted_count = pair_group[order], pair_count[order]
    first = np.r_[True, sorted_group[1:] != sorted_group[:-1]]
    top = np.zeros(len(size), dtype=np.int64)
    top[sorted_group[first]] = sorted_count[first]
    second_position = np.flatnonzero(first) + 1
    has_second = (second_position < len(sorted_group)) & (sorted_group[np.minimum(second_position, len(sorted_group) - 1)] == sorted_group[first])
    second = np.zeros(len(size), dtype=np.int64)
    second[sorted_group[first][has_second]] = sorted_count[second_position[has_second]]
    mine = pair_count[pair_of]
    n = size[group]
    best_other = np.where(mine < top[group], top[group], second[group])  # a tied top move is the second entry
    others_mine = mine - 1
    hit = (others_mine > best_other).astype(np.float64) + 0.5 * (others_mine == best_other)
    with np.errstate(divide="ignore", invalid="ignore"):
        same = np.where(n > 1, others_mine / np.maximum(n - 1, 1), np.nan)
    return {"n": n, "mine": mine, "same_as_random_other": same, "lookup_hit": np.where(n > 1, hit, np.nan),
            "distinct_moves": np.bincount(pair_group)[group]}


def lookup(source: list[dict[str, np.ndarray]], target: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Predict ``target`` decisions from the ``source`` decisions with the same version, colour and full history.

    Returns (how many source decisions share the history, whether their most common move is the move played).
    """
    version = np.concatenate([part["version"] for part in source] + [target["version"]])
    color = np.concatenate([part["color"] for part in source] + [target["color"]])
    hist = np.concatenate([part["hist"] for part in source] + [target["hist"]])
    group = group_ids(version, color, hist)
    cut = len(group) - len(target["move"])
    source_move = np.concatenate([part["move"] for part in source])
    table: dict[int, dict[int, int]] = {}
    for key, move in zip(group[:cut].tolist(), source_move.tolist()):
        counts = table.setdefault(key, {})
        counts[move] = counts.get(move, 0) + 1
    seen = np.array([sum(table[key].values()) if key in table else 0 for key in group[cut:].tolist()])
    hit = np.array([key in table and max(table[key], key=table[key].get) == move
                    for key, move in zip(group[cut:].tolist(), target["move"].tolist())])
    return seen, hit


def summary(stats: dict[str, np.ndarray], mask: np.ndarray, game: np.ndarray) -> dict[str, Any]:
    if not mask.any():
        return {"n": 0}
    return {"n": int(mask.sum()), "games": int(len(np.unique(game[mask]))),
            "same_move_as_random_other": float(np.nanmean(stats["same_as_random_other"][mask])),
            "leave_one_out_lookup_top1": float(np.nanmean(stats["lookup_hit"][mask])),
            "leave_one_out_lookup_top1_ci95_by_game": gglib.game_bootstrap(stats["lookup_hit"][mask], game[mask]),
            "median_group_size": float(np.median(stats["n"][mask]))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--net", action="append", default=[], metavar="LABEL=CHECKPOINT")
    parser.add_argument("--focus-version", type=int, default=None, help="also report this version (and later) alone")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--test-ranks", type=Path, default=None,
                        help="eval-test-ranks.npz from evaluate.py: also score table-plus-network on the test games")
    parser.add_argument("--out", type=Path, default=gglib.RUNS / "determinism.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    parts = {name: decisions(gglib.split(name)) for name in ("train", "val", "test")}
    pooled = {key: np.concatenate([parts[name][key] for name in parts]) for key in ("hist", "inputs", "version", "color", "ply", "game", "move")}

    groupings = {
        "full_history_same_version": group_ids(pooled["version"], pooled["color"], pooled["hist"]),
        "net_inputs_same_version": group_ids(pooled["version"], pooled["inputs"]),
        "net_inputs_any_version": group_ids(pooled["inputs"]),
    }
    stats = {name: leave_one_out(group, pooled["move"]) for name, group in groupings.items()}
    repeated = stats["full_history_same_version"]["n"] >= 2
    report: dict[str, Any] = {
        "team": gglib.TEAM,
        "decisions": int(len(pooled["move"])),
        "definitions": {
            "full_history_same_version": "same team version, colour, every observation it was shown and every move it played before the decision",
            "net_inputs_same_version": "same team version and identical network inputs (clock excluded)",
            "net_inputs_any_version": "identical network inputs (clock excluded), versions pooled",
            "same_move_as_random_other": "chance that a random other decision of the group is the same move",
            "leave_one_out_lookup_top1": "the most common move of the group's other decisions is the move played (tie = 0.5)",
            "population": "part A scores decisions whose full history occurs at least twice in the same version, under each grouping",
        },
        "decisions_with_repeated_full_history": int(repeated.sum()),
        "share_of_those_in_groups_where_the_moves_differ": float((stats["full_history_same_version"]["distinct_moves"][repeated] > 1).mean()),
    }
    scopes = {"all_versions": np.ones(len(repeated), dtype=bool)}
    if args.focus_version is not None:
        scopes[f"version_{args.focus_version}+"] = pooled["version"] >= args.focus_version
    for scope, scope_mask in scopes.items():
        block: dict[str, Any] = {"decisions": int(scope_mask.sum()), "with_repeated_full_history": int((repeated & scope_mask).sum())}
        for phase, low, high in (("all", 0, 10**9), *PHASES):
            mask = repeated & scope_mask & (pooled["ply"] >= low) & (pooled["ply"] < high)
            block[phase] = {"decisions_in_scope": int((scope_mask & (pooled["ply"] >= low) & (pooled["ply"] < high)).sum()),
                            **{name: summary(stats[name], mask, pooled["game"]) for name in groupings}}
        report[scope] = block

    # Different histories behind the same network inputs (same version): do they get the same move?
    full, coarse = stats["full_history_same_version"], stats["net_inputs_same_version"]
    collided = coarse["n"] > full["n"]
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = np.where(collided, (coarse["mine"] - full["mine"]) / np.maximum(coarse["n"] - full["n"], 1), np.nan)
    report["same_inputs_different_history"] = {
        "meaning": "decisions whose network inputs (same version) also occur with a different full history; "
                   "same_move = share of those other-history decisions that are the same move",
        **{phase: {"decisions_in_phase": int(((pooled["ply"] >= low) & (pooled["ply"] < high)).sum()),
                   "n": int((collided & (pooled["ply"] >= low) & (pooled["ply"] < high)).sum()),
                   "same_move": float(np.nanmean(cross[collided & (pooled["ply"] >= low) & (pooled["ply"] < high)]))
                   if (collided & (pooled["ply"] >= low) & (pooled["ply"] < high)).any() else None}
           for phase, low, high in (("all", 0, 10**9), *PHASES)},
    }

    # Part B: a table of the training games' moves by full history, scored on validation decisions.
    train, val = parts["train"], parts["val"]
    seen, hit = lookup([train], val)
    device = torch.device(args.device)
    paths = {"base": gglib.BASE_CHECKPOINT}
    for item in args.net:
        label, _, path = item.partition("=")
        paths[label] = Path(path).expanduser()
    val_split = gglib.load_split(gglib.split("val"))
    covered = seen >= 1
    ranks = {label: gglib.rank_rows(gglib.load_model(path, device), val_split.samples, val["row"][covered], device)["rank"]
             for label, path in paths.items()}
    held_out: dict[str, Any] = {"val_decisions": int(len(seen))}
    version_masks = {"all_versions": np.ones(len(seen), dtype=bool)}
    if args.focus_version is not None:
        version_masks[f"version_{args.focus_version}+"] = val["version"] >= args.focus_version
    for scope, scope_mask in version_masks.items():
        for least in (1, 5):
            for phase, low, high in (("all", 0, 10**9), *PHASES):
                mask = scope_mask & (seen >= least) & (val["ply"] >= low) & (val["ply"] < high)
                inside = mask[covered]
                entry: dict[str, Any] = {"n": int(mask.sum()), "of": int((scope_mask & (val["ply"] >= low) & (val["ply"] < high)).sum())}
                if mask.any():
                    entry["lookup_top1"] = float(hit[mask].mean())
                    entry["lookup_top1_ci95_by_game"] = gglib.game_bootstrap(hit[mask].astype(float), val["game"][mask])
                    for label, rank in ranks.items():
                        entry[f"{label}_top1"] = float((rank[inside] == 0).mean())
                held_out.setdefault(scope, {}).setdefault(f"seen_at_least_{least}", {})[phase] = entry
    report["held_out_full_history_lookup"] = held_out

    # Part C: on the test games, the table (training + validation games) where it applies, else a network.
    if args.test_ranks is not None:
        test = parts["test"]
        seen_test, hit_test = lookup([train, val], test)
        saved = np.load(args.test_ranks.expanduser())
        hybrid: dict[str, Any] = {"table": "most common move of the training and validation decisions with the same version, "
                                           "colour and full history; where there is none, the network's top move",
                                  "test_decisions": int(len(seen_test))}
        for label in [key.split("__rank__")[1] for key in saved.files if key.startswith(gglib.split("test") + "__rank__")]:
            net_hit = saved[f"{gglib.split('test')}__rank__{label}"] == 0
            if len(net_hit) != len(seen_test):
                raise SystemExit("saved test ranks do not line up with the test decisions")
            combined = np.where(seen_test >= 1, hit_test, net_hit).astype(float)
            block = {}
            for phase, low, high in (("all", 0, 10**9), *PHASES):
                mask = (test["ply"] >= low) & (test["ply"] < high)
                covered_here = mask & (seen_test >= 1)
                block[phase] = {
                    "n": int(mask.sum()), "covered_by_table": int(covered_here.sum()),
                    "net_top1": float(net_hit[mask].mean()), "hybrid_top1": float(combined[mask].mean()),
                    "hybrid_top1_ci95_by_game": gglib.game_bootstrap(combined[mask], test["game"][mask]),
                    "table_top1_where_covered": float(hit_test[covered_here].mean()) if covered_here.any() else None,
                    "net_top1_where_covered": float(net_hit[covered_here].mean()) if covered_here.any() else None,
                    "net_top1_where_not_covered": float(net_hit[mask & (seen_test == 0)].mean()) if (mask & (seen_test == 0)).any() else None,
                    "n_not_covered": int((mask & (seen_test == 0)).sum()),
                }
            hybrid[label] = block
        report["test_table_plus_network"] = hybrid
    args.out.expanduser().write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
