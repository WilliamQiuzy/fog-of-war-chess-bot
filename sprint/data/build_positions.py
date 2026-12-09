#!/usr/bin/env python3
"""Turn archived replays into the fitting data of the tuned evaluation.

    python -m sprint.data.build_positions --replays ~/fow/data/replays \
        --teams ~/fow/data/dataset/teams.json --out ~/fow/data/positions --workers 40

Every position of every game becomes one row: the true board from the mover's
side, the search library's feature counts for both sides (the same code the
evaluation runs, see sprint/search/features.hpp), and how the game ended for
the mover.  ``sprint.train.tune_eval`` fits the weights to these rows.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from sprint.data.build_dataset import game_index_for
from sprint.data.replay_store import _shard_paths, iter_shard_records
from sprint.search import pywrap

LOG = logging.getLogger("build_positions")
LOSS, DRAW, WIN = 0, 1, 2  # the game's result for the side to move in a row
_WHITE_RESULT = {"1-0": WIN, "0-1": LOSS, "1/2-1/2": DRAW}
POSITIONS_VERSION = 1


def encode_game(record: dict[str, Any], teams: dict[str, int], width: int) -> dict[str, np.ndarray]:
    """The rows of one archived game; raises ValueError for a game that cannot be replayed."""
    moves: list[str] = record["moves"]
    white_result = _WHITE_RESULT.get(record["result"])
    if white_result is None:
        raise ValueError(f"unfinished game: {record['result']!r}")
    try:
        rows, boards, features, phases = pywrap.game_features(moves)
    except pywrap.SearchError as error:
        raise ValueError(str(error)) from error
    if rows != len(moves):
        raise ValueError(f"{rows} positions for {len(moves)} moves")
    feature_rows = np.frombuffer(features, dtype=np.int16, count=rows * width).reshape(rows, width)
    if feature_rows.size and (feature_rows.min() < -128 or feature_rows.max() > 127):
        raise ValueError("a feature count does not fit in a byte")
    ply = np.arange(rows, dtype=np.uint16)
    white_to_move = ply % 2 == 0
    return {
        "board": np.frombuffer(boards, dtype=np.uint8, count=rows * 64).reshape(rows, 64).copy(),
        "feat": feature_rows.astype(np.int8),
        "phase": np.frombuffer(phases, dtype=np.int32, count=rows).astype(np.uint8),
        "result": np.where(white_to_move, white_result, WIN - white_result).astype(np.uint8),
        "ply": ply,
        "left": (rows - ply).astype(np.uint16),
        "game": np.full(rows, game_index_for(record["id"]), dtype=np.int64),
        "white_team": np.full(rows, teams.get(record.get("whitePlayerId"), -1), dtype=np.int16),
        "black_team": np.full(rows, teams.get(record.get("blackPlayerId"), -1), dtype=np.int16),
    }


def build_shard(source: Path, target: Path, teams: dict[str, int], skip_ids: frozenset[str]) -> dict[str, Any]:
    """Encode one replay shard into one ``.npz``; ``skip_ids`` are games an earlier shard already provides."""
    names = pywrap.eval_layout()
    games: list[dict[str, np.ndarray]] = []
    seen: set[str] = set(skip_ids)
    errors = 0
    for record in iter_shard_records(source):
        if not record.get("moves") or record["id"] in seen:
            continue
        seen.add(record["id"])
        try:
            games.append(encode_game(record, teams, 2 * len(names)))
        except (ValueError, KeyError) as error:
            errors += 1
            LOG.warning("%s: %s", record.get("id", "?"), error)
    summary = {"shard": source.name, "games": len(games), "errors": errors, "rows": 0}
    if games:
        arrays = {key: np.concatenate([game[key] for game in games]) for key in games[0]}
        arrays["features"] = np.asarray(names)
        arrays["positions_version"] = np.asarray(POSITIONS_VERSION)
        summary["rows"] = int(len(arrays["ply"]))
        temp = target.with_name("tmp-" + target.name)  # must not match the pos-*.npz pattern
        np.savez_compressed(temp, **arrays)
        os.replace(temp, target)
    return summary


def _job(args: tuple[str, str, dict[str, int], frozenset[str]]) -> dict[str, Any]:
    source, target, teams, skip_ids = args
    return build_shard(Path(source), Path(target), teams, skip_ids)


def build_all(replays: Path, teams_path: Path, out: Path, workers: int, limit: int | None = None) -> dict[str, int]:
    """Encode every finished replay shard (the newest may still be open in the fetcher); return totals."""
    out.mkdir(parents=True, exist_ok=True)
    teams: dict[str, int] = json.loads(teams_path.read_text())
    jobs = []
    earlier: set[str] = set()
    for source in _shard_paths(replays, "compact")[:-1]:
        number = int(source.name.split("-")[1].split(".")[0])
        ids = {record["id"] for record in iter_shard_records(source) if "id" in record}
        jobs.append((str(source), str(out / f"pos-{number:05d}.npz"), teams, frozenset(ids & earlier)))
        earlier |= ids
    jobs = jobs[:limit] if limit is not None else jobs
    LOG.info("%d shards to encode with %d workers", len(jobs), workers)
    totals = {"games": 0, "rows": 0, "errors": 0}
    with ProcessPoolExecutor(max_workers=max(1, workers)) as pool:
        for summary in pool.map(_job, jobs):
            for key in totals:
                totals[key] += summary[key]
    LOG.info("done %s", json.dumps(totals))
    return totals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--replays", type=Path, required=True)
    parser.add_argument("--teams", type=Path, required=True, help="teams.json of the training dataset")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--limit", type=int, default=None, help="encode at most this many shards")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    build_all(args.replays.expanduser(), args.teams.expanduser(), args.out.expanduser(), args.workers, args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
