#!/usr/bin/env python3
"""The judge: snapshots of a run play a bot they never trained against, through the official referee.

    python -m sprint.rl.judge --run ~/fow-sprint/runs/rl-a --opponent "python -m sprint.bot.hybrid_bot ..." \
        --pairs 100 --anchor-pairs 200 --workers 12

Each judged snapshot plays as the network-only bot (``sprint.bot.net_bot``) in two modes, with the
same seeds as every other snapshot so that all of them meet the same opening lines:

    greedy    sampled at the training temperature for its first ``--sample-moves`` moves, then always
              the likeliest move -- how a policy would be put to use;
    sampled   sampled at the training temperature all game -- the very policy the run optimises.

The starting policy (``snap-000000.pt``) is judged first and the run's last snapshot (named in
``FINAL``) last, both over ``--anchor-pairs`` colour-swapped pairs a mode; in between it is always
the newest snapshot not yet judged, over ``--pairs``.  One JSON line per snapshot and mode goes to
``judge.jsonl``; replays to ``judge/<snapshot>-<mode>/``.  Two processes can share a run, each
playing one of the modes (``--modes``).
"""
from __future__ import annotations

import argparse
import json
import logging
import math
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Iterable
from pathlib import Path

LOG = logging.getLogger("judge")
REPO = Path(__file__).resolve().parents[2]
FIRST = "snap-000000.pt"
MODES = ("greedy", "sampled")


def elo(score: float, games: int) -> float:
    """Rating difference a score stands for, with the score kept half a point away from 0% and 100%."""
    edge = 0.5 / max(1, games)
    clipped = min(max(score, edge), 1.0 - edge)
    return 400.0 * math.log10(clipped / (1.0 - clipped))


def pair_statistics(games: list[dict]) -> tuple[float, float]:
    """Mean score of bot A and its standard error over colour-swapped pairs (the unit that is independent)."""
    points: dict[int, list[float]] = {}
    for game in games:
        result = game["result"]
        won = 0.5 if result == "1/2-1/2" else float((result == "1-0") == game["a_is_white"])
        points.setdefault(game["pair"], []).append(won)
    means = [sum(values) / len(values) for values in points.values()]
    if not means:
        raise ValueError("no games")
    mean = sum(means) / len(means)
    if len(means) < 2:
        return mean, float("nan")
    spread = sum((value - mean) ** 2 for value in means) / (len(means) - 1)
    return mean, math.sqrt(spread / len(means))


def next_snapshot(pool: list[str], judged: set[str], final: str | None) -> str | None:
    """The starting policy first, the run's last snapshot once it is named, else the newest not yet judged."""
    if FIRST in pool and FIRST not in judged:
        return FIRST
    if final is not None:
        return final if final not in judged else None
    waiting = [name for name in pool if name not in judged]
    return max(waiting) if waiting else None


def own_snapshots(pool: Iterable[str]) -> list[str]:
    """The pool's members the run itself made: an earlier run's policies seeded as opponents are not judged."""
    return [name for name in pool if name.startswith("snap-")]


def complete_snapshots(judged: set[tuple[str, str]], modes: Iterable[str]) -> set[str]:
    """The snapshots that have a line for every one of ``modes``."""
    wanted = tuple(modes)
    return {name for name, _ in judged if all((name, mode) in judged for mode in wanted)}


def candidate_command(checkpoint: Path, mode: str, temperature: float, sample_moves: int) -> str:
    """The network-only bot's command for a judging mode; ``{seed}`` is left for the arena to fill in."""
    if mode not in MODES:
        raise ValueError(f"unknown mode {mode!r}")
    opening = f" --sample-moves {sample_moves}" if mode == "greedy" else ""
    return (f"python -m sprint.bot.net_bot --checkpoint {shlex.quote(str(checkpoint))} "
            f"--temperature {temperature}{opening} --seed {{seed}}")


def read_final(run: Path) -> str | None:
    try:
        return (run / "FINAL").read_text().strip() or None
    except FileNotFoundError:
        return None


def judge_snapshot(run: Path, name: str, mode: str, pairs: int, args: argparse.Namespace) -> dict:
    """Play one snapshot against the opponent in one mode and return its line for judge.jsonl."""
    label = f"{name.removesuffix('.pt')}-{mode}"
    out = run / "judge" / label
    candidate = candidate_command(run / "policy" / name, mode, args.temperature, args.sample_moves)
    command = [sys.executable, "-m", "sprint.arena.local", "--a", candidate, "--b", args.opponent,
               "--pairs", str(pairs), "--base", str(args.base), "--increment", str(args.increment),
               "--workers", str(args.workers), "--seed-base", str(args.seed_base), "--out", str(out)]
    started = time.monotonic()
    path = os.pathsep.join(filter(None, [str(REPO), os.environ.get("PYTHONPATH")]))
    with (run / "judge" / f"{label}.log").open("w") as log:
        subprocess.run(command, cwd=REPO, env={**os.environ, "PYTHONPATH": path}, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    summary = json.loads((out / "summary.json").read_text())
    games = [json.loads(line) for line in (out / "games.jsonl").read_text().splitlines()]
    score, error = pair_statistics(games)
    overall = summary["overall"]
    spread = error / max(score * (1.0 - score), 1e-9) * 400.0 / math.log(10.0)
    return {"snapshot": name, "mode": mode, "version": int(name.removesuffix(".pt").split("-")[1]), "pairs": pairs,
            "games": overall["games"], "wins": overall["wins"], "draws": overall["draws"],
            "losses": overall["losses"], "score": round(score, 4), "score_se": round(error, 4),
            "elo": round(elo(score, overall["games"]), 1), "elo_se": round(spread, 1),
            "a_failures": summary["a_failures"], "b_failures": summary["b_failures"],
            "distinct_games": summary["distinct_games"], "mean_plies": summary["mean_plies"],
            "seconds": round(time.monotonic() - started, 1)}


def parse_arguments(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--opponent", required=True, help="the judge bot's command; {seed} and {pair} are filled in")
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--anchor-pairs", type=int, default=200, help="pairs for the first and the last snapshot")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--seed-base", type=int, default=900_000)
    parser.add_argument("--base", type=float, default=180.0)
    parser.add_argument("--increment", type=float, default=2.0)
    parser.add_argument("--temperature", type=float, default=0.5, help="the run's training temperature")
    parser.add_argument("--sample-moves", type=int, default=4, help="greedy mode: own moves sampled before that")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES),
                        help="the modes this process plays")
    parser.add_argument("--poll", type=float, default=15.0, help="seconds between looks for a new snapshot")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_arguments(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run = args.run.expanduser()
    (run / "judge").mkdir(parents=True, exist_ok=True)
    record = run / "judge.jsonl"
    done = [json.loads(line) for line in record.read_text().splitlines()] if record.exists() else []
    judged = {(row["snapshot"], row["mode"]) for row in done}
    while True:
        final = read_final(run)
        try:
            pool = own_snapshots(json.loads((run / "policy" / "pool.json").read_text())["snapshots"])
        except (OSError, ValueError, KeyError):
            pool = []
        name = next_snapshot(pool, complete_snapshots(judged, args.modes), final)
        if name is None:
            if final is not None:
                return 0
            time.sleep(args.poll)
            continue
        pairs = args.anchor_pairs if name in (FIRST, final) else args.pairs
        for mode in args.modes:
            if (name, mode) in judged:
                continue
            LOG.info("judging %s (%s) over %d pairs", name, mode, pairs)
            row = judge_snapshot(run, name, mode, pairs, args)
            with record.open("a", encoding="utf-8") as log:
                log.write(json.dumps(row) + "\n")
            judged.add((name, mode))
            LOG.info("%s %s: %.1f%% +- %.1f%% of %d games (Elo %+.0f +- %.0f)", name, mode, 100 * row["score"],
                     100 * row["score_se"], row["games"], row["elo"], row["elo_se"])


if __name__ == "__main__":
    raise SystemExit(main())
