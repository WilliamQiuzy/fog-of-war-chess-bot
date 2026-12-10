#!/usr/bin/env python3
"""Encode one team's games (Greek Gift, with a Knight Vision control set, or Knight Vision) into trainer-format shards.

    cd ~/fow-sprint/repo && PYTHONPATH=.:../runs/analysis/clone-2026-11-23 \
        ../.venv/bin/python ../runs/analysis/clone-2026-11-23/build_gg_data.py --team kv --workers 3

The split is fixed here, before any model is run:

* test  = the most recent 10% of the team's games by ``createdAt`` (ceil(0.1 * N) games);
* val   = of the remaining games, those whose stable hash (``game_index_for(id)``) is 0 mod 12;
* train = the rest.

Every ply of every game is encoded with the repo's own ``encode_game`` (so the
features are exactly the trainer's); the extra per-row array ``target`` marks the
decisions made by the team being imitated.  One folder per split, each holding
``ds-NNNNN.npz`` shards that ``sprint.train.data.Samples.load`` can read.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from sprint.data import features as F
from sprint.data.build_dataset import _WHITE_RESULT, _concatenate, encode_game, game_index_for

LOG = logging.getLogger("build_gg_data")
ROOT = Path.home() / "fow-sprint"
LEADERS = ROOT / "runs/analysis/leader-2026-11-22"
TEAMS = ROOT / "data/dataset/teams.json"
TEST_FRACTION = 0.10
VAL_MODULUS = 12
GAMES_PER_SHARD = 700


def read_games(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def split_games(games: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Time split for the test set, hash split for validation; input order does not matter."""
    ordered = sorted(games, key=lambda record: (record["createdAt"], record["id"]))
    test_count = math.ceil(TEST_FRACTION * len(ordered))
    earlier, test = ordered[:-test_count], ordered[-test_count:]
    val = [record for record in earlier if game_index_for(record["id"]) % VAL_MODULUS == 0]
    train = [record for record in earlier if game_index_for(record["id"]) % VAL_MODULUS != 0]
    return {"train": train, "val": val, "test": test}


def history_keys(arrays: dict[str, np.ndarray], side_is_white: bool) -> np.ndarray:
    """Per target row, a 64-bit hash of everything the team had been shown and had played before deciding.

    A row's last two observation frames are the team's observations at the previous ply and at
    this one, so chaining them over the team's consecutive decisions covers every ply once; the
    team's own earlier moves are chained in as well.  The clock is not part of it.  Rows of the
    other side get 0.  Squares are in the mover's canonical orientation, so the colour is hashed too.
    """
    keys = np.zeros(len(arrays["ply"]), dtype=np.uint64)
    state = hashlib.blake2b(b"white" if side_is_white else b"black", digest_size=16).digest()
    obs, move_from, move_to, promo = arrays["obs"], arrays["move_from"], arrays["move_to"], arrays["promo"]
    for row in np.flatnonzero(arrays["target"]):
        state = hashlib.blake2b(state + obs[row, -2].tobytes() + obs[row, -1].tobytes(), digest_size=16).digest()
        keys[row] = int.from_bytes(state[:8], "big")
        state = hashlib.blake2b(state + bytes((int(move_from[row]), int(move_to[row]), int(promo[row]))), digest_size=16).digest()
    return keys


def encode_shard(job: tuple[list[dict[str, Any]], str, dict[str, int]]) -> dict[str, Any]:
    """Encode one list of games into one shard file; return counts."""
    records, target_path, teams = job
    games: list[dict[str, np.ndarray]] = []
    errors: list[dict[str, str]] = []
    table: dict[str, list[Any]] = {name: [] for name in ("g_id", "g_created", "g_side", "g_version", "g_result", "g_plies")}
    for record in records:
        try:
            arrays = encode_game(record, game_index_for(record["id"]), teams)
        except (ValueError, KeyError, IndexError) as error:
            errors.append({"id": record.get("id", "?"), "error": f"{type(error).__name__}: {error}"})
            continue
        side_is_white = record["side"] == "white"
        arrays["target"] = arrays["color"] == int(side_is_white)  # color is int(mover): 1 for White
        arrays["hist"] = history_keys(arrays, side_is_white)
        games.append(arrays)
        table["g_id"].append(record["id"])
        table["g_created"].append(record["createdAt"])
        table["g_side"].append(int(side_is_white))
        table["g_version"].append(record["whiteVersion" if side_is_white else "blackVersion"] or 0)
        table["g_result"].append(_WHITE_RESULT[record["result"]])
        table["g_plies"].append(len(record["moves"]))
    target = Path(target_path)
    summary = {"shard": target.name, "games": len(games), "errors": len(errors), "rows": 0, "targets": 0}
    if games:
        merged = _concatenate(games)
        merged.update({name: np.asarray(values) for name, values in table.items()})
        merged["feature_version"] = np.asarray(F.FEATURE_VERSION)
        summary["rows"] = int(len(merged["ply"]))
        summary["targets"] = int(merged["target"].sum())
        temp = target.with_name("tmp-" + target.name)
        np.savez_compressed(temp, **merged)
        os.replace(temp, target)
    if errors:
        target.with_suffix(".errors.json").write_text(json.dumps(errors, indent=1) + "\n")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--team", choices=("gg", "kv"), default="gg", help="whose games: gg.jsonl or kv.jsonl")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    source = LEADERS / f"{args.team}.jsonl"
    out: Path = (args.out or ROOT / f"data/{args.team}-clone").expanduser()
    out.mkdir(parents=True, exist_ok=True)
    teams: dict[str, int] = json.loads(TEAMS.read_text())
    (out / "teams.json").write_text(json.dumps(teams, indent=1) + "\n")

    splits = split_games(read_games(source))
    test_start = splits["test"][0]["createdAt"]
    sets = {f"{args.team}-{name}": records for name, records in splits.items()}
    manifest = {
        "source": str(source),
        "rule": f"test = last ceil({TEST_FRACTION} * N) games by createdAt; val = game_index_for(id) % {VAL_MODULUS} == 0 "
                "among the earlier games; train = the rest",
        "test_first_created": test_start, "test_last_created": splits["test"][-1]["createdAt"],
        "train_last_created": max(record["createdAt"] for record in splits["train"] + splits["val"]),
    }
    if args.team == "gg":
        # Control: Knight Vision's own decisions in games from the same period as the test set.
        control_source = LEADERS / "kv.jsonl"
        test_ids = {record["id"] for record in splits["test"]}
        control = sorted((record for record in read_games(control_source) if record["createdAt"] >= test_start),
                         key=lambda record: (record["createdAt"], record["id"]))
        train_ids = {record["id"] for record in splits["train"]} | {record["id"] for record in splits["val"]}
        overlap = sum(record["id"] in train_ids for record in control)
        if overlap:
            raise SystemExit(f"{overlap} control games are also training or validation games")
        sets["kv-test"] = control
        manifest.update(control_source=str(control_source),
                        control_rule="kv-test = Knight Vision games created at or after the first test game",
                        control_games_also_in_gg_test=sum(record["id"] in test_ids for record in control))
    manifest["games"] = {name: [record["id"] for record in records] for name, records in sets.items()}
    (out / "split.json").write_text(json.dumps(manifest) + "\n")

    jobs = []
    for name, records in sets.items():
        folder = out / name
        folder.mkdir(exist_ok=True)
        for number, start in enumerate(range(0, len(records), GAMES_PER_SHARD)):
            jobs.append((records[start:start + GAMES_PER_SHARD], str(folder / f"ds-{number:05d}.npz"), teams))
        LOG.info("%s: %d games", name, len(records))
    totals: dict[str, dict[str, int]] = {}
    with ProcessPoolExecutor(max_workers=max(1, min(3, args.workers))) as pool:
        for job, summary in zip(jobs, pool.map(encode_shard, jobs)):
            name = Path(job[1]).parent.name
            bucket = totals.setdefault(name, {"games": 0, "errors": 0, "rows": 0, "targets": 0})
            for key in bucket:
                bucket[key] += summary[key]
            LOG.info("encoded %s/%s", name, json.dumps(summary))
    (out / "build-summary.json").write_text(json.dumps(totals, indent=1) + "\n")
    LOG.info("done %s", json.dumps(totals))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
