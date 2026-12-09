#!/usr/bin/env python3
"""Turn archived replays into the fitting data of the learned opponent model.

    python -m sprint.data.build_oppdata --replays ~/fow/data/replays --leaderboard ~/fow/data/leaderboard.json \
        --out ~/fow/data/oppdata --eval-weights ~/fow/runs/eval-v4/eval.json --workers 80

Every position in which a team rated ``--min-rating`` or more was to move becomes one row: the position as the
network sees it (sprint/search/oppnet.hpp), the mover's moves, which of them the other side could not tell from
the one played, the hand-written model's weight for each, and the move played.  ``sprint.train.train_opp``
fits the network to these rows.
"""
from __future__ import annotations

import argparse
import datetime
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

LOG = logging.getLogger("build_oppdata")
OPPDATA_VERSION = 1
FIRST_PLY = 2          # the very first moves say nothing
EPOCH = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)


def played_on(record: dict[str, Any]) -> float:
    """Days from the start of 2026 to the game (teams change their bots: a fit may want the recent ones); -1 if unknown."""
    stamp = str(record.get("createdAt") or "")
    try:   # "2026-11-18T03:09:37.675666891+00:00": more digits than fromisoformat takes
        when = datetime.datetime.fromisoformat(stamp[:19]).replace(tzinfo=datetime.timezone.utc)
    except ValueError:
        return -1.0
    return (when - EPOCH).total_seconds() / 86400.0

MIN_MOVES = 12         # games shorter than this are accidents


def encode_game(record: dict[str, Any], rating: dict[str, float], floor: float,
                weights: list[int] | None, relations: bool = False, memory: bool = False) -> dict[str, np.ndarray] | None:
    """The rows of one archived game in which a team rated ``floor`` or more moved; None if there are none."""
    moves: list[str] = record["moves"]
    white, black = rating.get(record.get("whitePlayerId")), rating.get(record.get("blackPlayerId"))
    if len(moves) < MIN_MOVES or (white is None and black is None):
        return None
    data = pywrap.game_tokens(moves, weights, relations=relations, memory=memory)
    rows = len(moves)
    ply = np.arange(rows, dtype=np.uint16)
    white_moves = ply % 2 == 0
    mover = np.where(white_moves, white if white is not None else 0.0, black if black is not None else 0.0).astype(np.float32)
    other = np.where(white_moves, black if black is not None else 0.0, white if white is not None else 0.0).astype(np.float32)
    keep = (mover >= floor) & (ply >= FIRST_PLY) & (data["played"] >= 0) & (data["counts"] > 1)
    if not keep.any():
        return None
    out = {key: value[keep] for key, value in data.items()}
    if "hand" in out:  # log of the class's share of the hand-written model's weight
        hand = out.pop("hand").astype(np.float64)
        total = hand.sum(axis=1, keepdims=True)
        with np.errstate(divide="ignore"):
            out["hand"] = np.where(hand > 0, np.log(hand / np.maximum(total, 1e-30)), -30.0).astype(np.float16)
    out["ply"] = ply[keep]
    out["mover_rating"] = mover[keep]
    out["other_rating"] = other[keep]
    out["game"] = np.full(int(keep.sum()), game_index_for(record["id"]), dtype=np.int64)
    out["day"] = np.full(int(keep.sum()), played_on(record), dtype=np.float32)
    # How long the mover thought (from the archived clocks), and which of its own moves this was: a team can be
    # told from its thinking times.  -1 where the clocks are missing.
    clocks, control = record.get("clocks") or [], record.get("tc") or [0.0, 0.0]
    used = np.full(rows, -1.0, dtype=np.float32)
    if len(clocks) == rows + 1:
        for move in range(rows):
            side = move % 2
            used[move] = max(0.0, float(clocks[move][side]) - float(clocks[move + 1][side]) + float(control[1]))
    out["used"] = used[keep]
    out["seat_move"] = (ply[keep] // 2).astype(np.int16)
    out["white"] = white_moves[keep]
    return out


def build_shard(source: Path, target: Path, rating: dict[str, float], floor: float, weights: list[int] | None,
                skip_ids: frozenset[str], relations: bool = False, memory: bool = False) -> dict[str, Any]:
    games: list[dict[str, np.ndarray]] = []
    seen: set[str] = set(skip_ids)
    errors = 0
    for record in iter_shard_records(source):
        if not record.get("moves") or record["id"] in seen:
            continue
        seen.add(record["id"])
        try:
            rows = encode_game(record, rating, floor, weights, relations, memory)
        except (pywrap.SearchError, KeyError) as error:
            errors += 1
            LOG.warning("%s: %s", record.get("id", "?"), error)
            continue
        if rows is not None:
            games.append(rows)
    summary = {"shard": source.name, "games": len(games), "errors": errors, "rows": 0}
    if games:
        arrays = {key: np.concatenate([game[key] for game in games]) for key in games[0]}
        arrays["oppdata_version"] = np.asarray(OPPDATA_VERSION)
        arrays["relations"] = np.asarray(int(relations))
        summary["rows"] = int(len(arrays["ply"]))
        temp = target.with_name("tmp-" + target.name)
        np.savez(temp, **arrays)
        os.replace(temp, target)
    return summary


def _job(args: tuple[str, str, dict[str, float], float, list[int] | None, frozenset[str], bool, bool]) -> dict[str, Any]:
    source, target, rating, floor, weights, skip_ids, relations, memory = args
    return build_shard(Path(source), Path(target), rating, floor, weights, skip_ids, relations, memory)


def build_all(replays: Path, leaderboard: Path, out: Path, floor: float, weights: list[int] | None, workers: int,
              limit: int | None = None, relations: bool = False, memory: bool = False) -> dict[str, int]:
    out.mkdir(parents=True, exist_ok=True)
    board = json.loads(leaderboard.read_text())
    rating = {player["id"]: float(player["rating"]) for player in board["players"] if player.get("rating") is not None}
    jobs = []
    earlier: set[str] = set()
    for source in _shard_paths(replays, "compact"):
        number = int(source.name.split("-")[1].split(".")[0])
        ids = {record["id"] for record in iter_shard_records(source) if "id" in record}
        jobs.append((str(source), str(out / f"opp-{number:05d}.npz"), rating, floor, weights, frozenset(ids & earlier),
                     relations, memory))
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
    parser.add_argument("--leaderboard", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--min-rating", type=float, default=1500.0)
    parser.add_argument("--eval-weights", type=Path, default=None, help="evaluation of the hand-written model to compare with")
    parser.add_argument("--relations", action="store_true",
                        help="tokens that also say whether a piece is attacked and whether it is guarded")
    parser.add_argument("--memory", action="store_true",
                        help="also the pieces the mover remembers from earlier turns (oppnet.hpp, kOppMemoryTokens)")
    parser.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    parser.add_argument("--limit", type=int, default=None, help="encode at most this many shards")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    weights = list(pywrap.read_eval_weights(args.eval_weights.expanduser())) if args.eval_weights else None
    build_all(args.replays.expanduser(), args.leaderboard.expanduser(), args.out.expanduser(), args.min_rating, weights,
              args.workers, args.limit, args.relations, args.memory)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
