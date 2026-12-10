#!/usr/bin/env python3
"""How predictable is Greek Gift where its exact situation recurs?

    cd ~/fow-sprint/repo && PYTHONPATH=.:../runs/analysis/clone-2026-11-23 \
        ../.venv/bin/python ../runs/analysis/clone-2026-11-23/ceiling.py --net clone=~/fow-sprint/runs/gg-clone/ckpt-best.pt

A decision's key is everything the network is given except the clock.  For validation decisions
whose key occurs at least ``--min-count`` times among the training decisions, a lookup table that
plays the most common training move for that key is scored against the networks on the same
decisions.  No deterministic function of these inputs can beat the table by more than its
sampling error there, so the table shows how much of the miss rate is Greek Gift varying its
own play (the test games are not used).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

import gglib

KEY_FIELDS = ("obs", "seen_type", "seen_age", "unseen_age", "lost_now", "own_moves", "rights", "captured", "ply")
PHASES = (("ply<8", 0, 8), ("ply8-19", 8, 20), ("ply20-59", 20, 60), ("ply60+", 60, 10**9))


def keys_and_moves(split: gglib.Split, rows: np.ndarray) -> tuple[list[bytes], np.ndarray]:
    tensors = split.samples.tensors
    fields = [np.ascontiguousarray(tensors[name].numpy()[rows]).reshape(len(rows), -1) for name in KEY_FIELDS]
    keys = []
    for index in range(len(rows)):
        digest = hashlib.blake2b(digest_size=12)
        for field in fields:
            digest.update(field[index].tobytes())
        keys.append(digest.digest())
    moves = (tensors["move_from"].numpy()[rows].astype(np.int64) * 64 + tensors["move_to"].numpy()[rows]) * 8 \
        + tensors["promo"].numpy()[rows]
    return keys, moves


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--net", action="append", default=[], metavar="LABEL=CHECKPOINT")
    parser.add_argument("--min-count", type=int, default=20)
    parser.add_argument("--min-version", type=int, default=None,
                        help="build the table from, and score, only decisions of this version of the team and later")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--out", type=Path, default=gglib.RUNS / "ceiling.json")
    args = parser.parse_args()
    torch.set_num_threads(1)
    train, val = gglib.load_split(gglib.split("train")), gglib.load_split(gglib.split("val"))
    train_rows, val_rows = train.targets, val.targets
    if args.min_version is not None:
        train_rows = train_rows[train.rows["version"][train_rows] >= args.min_version]
        val_rows = val_rows[val.rows["version"][val_rows] >= args.min_version]
    train_keys, train_moves = keys_and_moves(train, train_rows)
    table: dict[bytes, Counter[int]] = defaultdict(Counter)
    for key, move in zip(train_keys, train_moves.tolist()):
        table[key][move] += 1
    val_keys, val_moves = keys_and_moves(val, val_rows)
    counts = np.array([sum(table[key].values()) if key in table else 0 for key in val_keys])
    lookup_hit = np.array([key in table and table[key].most_common(1)[0][0] == move
                           for key, move in zip(val_keys, val_moves.tolist())])
    lookup_top3 = np.array([key in table and move in [m for m, _ in table[key].most_common(3)]
                            for key, move in zip(val_keys, val_moves.tolist())])
    covered = counts >= args.min_count
    ply = val.rows["ply"][val_rows]

    device = torch.device(args.device)
    paths = {"base": gglib.BASE_CHECKPOINT}
    for item in args.net:
        label, _, path = item.partition("=")
        paths[label] = Path(path).expanduser()
    ranks = {label: gglib.rank_rows(gglib.load_model(path, device), val.samples, val_rows[covered], device)["rank"]
             for label, path in paths.items()}

    def block(mask: np.ndarray) -> dict[str, object]:
        inside = mask[covered]
        return {"n": int(mask.sum()),
                "lookup_top1": float(lookup_hit[mask].mean()) if mask.any() else float("nan"),
                "lookup_top3": float(lookup_top3[mask].mean()) if mask.any() else float("nan"),
                **{f"{label}_top1": float((rank[inside] == 0).mean()) if inside.any() else float("nan")
                   for label, rank in ranks.items()},
                **{f"{label}_top3": float((rank[inside] < 3).mean()) if inside.any() else float("nan")
                   for label, rank in ranks.items()}}

    report = {
        "key": "all network inputs except the clock: " + ", ".join(KEY_FIELDS),
        "min_count": args.min_count, "min_version": args.min_version, "team": gglib.TEAM,
        "train_decisions": int(len(train_keys)), "distinct_train_keys": int(len(table)),
        "val_decisions": int(len(val_rows)), "val_decisions_covered": int(covered.sum()),
        "val_decisions_with_any_match": int((counts > 0).sum()),
        "covered": block(covered),
        "covered_by_phase": {name: block(covered & (ply >= low) & (ply < high)) for name, low, high in PHASES},
        "covered_ply_quantiles": [float(q) for q in np.percentile(ply[covered], [50, 90, 99, 100])] if covered.any() else [],
    }
    args.out.expanduser().write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
